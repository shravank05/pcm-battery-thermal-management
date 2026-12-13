"""Distributed conservative enthalpy FEM and semi-implicit Taylor-Hood flow.
The thermal solve uses exact enthalpy differences at quadrature points.
The fluid occupies PCM only. The linear system is restricted to active PCM
DOFs; homogeneous constraints are reconstructed as exact zero values.
"""
import csv, json, math, time, sys, traceback
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import ufl
from basix.ufl import element, mixed_element
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, io
from dolfinx.fem.petsc import NonlinearProblem
from .materials import PhaseLaw
from .flow_utils import collapse_map
from .flow_utils import union_ids, classify_local
from .momentum import FlowLinearSolver
from .geometry import BATTERY, PCM, ENCLOSURE, EXTERIOR, BATTERY_INTERFACE, ENCLOSURE_INTERFACE

S=PETSc.ScalarType


class StepRejected(RuntimeError):
    """A converged collective call reported an unacceptable numerical step."""


def stage(comm, message):
    if comm.rank == 0:
        print(f'[PCM] {message}', flush=True)



@contextmanager
def collective_writer(comm, path):
    writer = io.XDMFFile(comm, str(path), 'w')
    try:
        yield writer
    except Exception:
        # Do not attempt a collective HDF5 close while another rank is in a
        # different collective. Preserve the traceback and terminate the job.
        print(f'[PCM rank {comm.rank}] Fatal error in transient/output stage',
              file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.stderr.flush()
        comm.Abort(1)
        raise
    else:
        writer.close()


class Model:
    def __init__(self, data, cfg):
        self.cfg=cfg
        self.mesh=data.mesh
        self.comm=self.mesh.comm
        self.ct=data.cell_tags
        self.ft=data.facet_tags
        if self.ct is None or self.ft is None:
            raise RuntimeError('Missing volume or surface tags')
        d=self.mesh
        self.dim=d.topology.dim
        d.topology.create_connectivity(self.dim-1,self.dim)
        d.topology.create_connectivity(self.dim,self.dim-1)
        n=cfg['numerics']
        th=cfg['thermal']
        mats=cfg['materials']
        ph=cfg['physics']['phase_change']
        self.flow_enabled=bool(cfg['physics']['flow_enabled'])
        if n['coupling']!='staggered_oseen':
            raise ValueError('Only staggered_oseen is implemented')
        self.Tref=float(th['initial_temperature_K'])
        self.ambient=float(th['ambient_temperature_K'])
        self.h_ext=float(th['convection_coefficient_W_m2K'])
        self.dt=fem.Constant(d,S(cfg['simulation']['timestep_s']))
        self.dx=ufl.Measure('dx',domain=d,subdomain_data=self.ct,metadata={'quadrature_degree':int(n['quadrature_degree'])})
        self.ds=ufl.Measure('ds',domain=d,subdomain_data=self.ft,metadata={'quadrature_degree':int(n['quadrature_degree'])})
        stage(self.comm, 'Assembling material volumes and exterior area')
        # Verify every owned tetrahedron has exactly one recognised material tag.
        nc = d.topology.index_map(self.dim).size_local
        ids = self.ct.indices[self.ct.indices < nc]
        vals = self.ct.values[self.ct.indices < nc]
        valid = (np.array_equal(np.sort(ids), np.arange(nc))
                 and np.isin(vals, (BATTERY, PCM, ENCLOSURE)).all())
        if not self.comm.allreduce(bool(valid), op=MPI.LAND):
            raise RuntimeError('Incomplete or invalid material tags on owned cells')
        self.volumes={i:self.scalar(1*self.dx(i)) for i in (BATTERY,PCM,ENCLOSURE)}
        self.region_ids=[i for i,v in self.volumes.items() if v>0]
        if self.volumes[BATTERY]<=0 or self.volumes[PCM]<=0:
            raise RuntimeError('Missing battery or PCM cells')
        self.area=self.scalar(1*self.ds(EXTERIOR))
        if self.area<=0:
            raise RuntimeError('Missing exterior faces')
        self.heat_power=fem.Constant(d,S(0))
        load=th['load']
        mode=load['mode']
        if mode=='constant_power':
            self.power=float(load['power_W'])
        elif mode=='constant_volumetric':
            self.power=float(load['power_density_W_m3'])*self.volumes[BATTERY]
        elif mode=='power_history':
            self.power_history=np.asarray(load['history_s_W'],dtype=float)
            if self.power_history.ndim!=2 or self.power_history.shape[1]!=2 or len(self.power_history)<2 or not np.all(np.diff(self.power_history[:,0])>0):
                raise ValueError('power_history requires strictly increasing [time_s, power_W] pairs')
            self.power=float(np.interp(0,self.power_history[:,0],self.power_history[:,1]))
        else:
            raise ValueError(f'Unsupported load mode {mode}')
        self.heat_power.value=S(self.power/self.volumes[BATTERY])
        stage(self.comm, "Creating thermal and output spaces")
        self.VT=fem.functionspace(d,('Lagrange',1))
        self.T=fem.Function(self.VT,name='Temperature_K')
        self.T.x.array[:]=self.Tref
        self.T.x.scatter_forward()
        self.T0=fem.Function(self.VT)
        self.T0.x.array[:]=self.T.x.array
        self.T0.x.scatter_forward()
        self.Vout=fem.functionspace(d,('Lagrange',1,(3,)))
        self.uout=fem.Function(self.Vout,name='Velocity_m_s')
        self.fout=fem.Function(self.VT,name='Liquid_fraction_from_temperature')
        self.pout=fem.Function(self.VT,name='Pressure_Pa_relative')
        self.battery_dofs=fem.locate_dofs_topological(self.VT,self.dim,self.ct.find(BATTERY))
        self.pcm_dofs=fem.locate_dofs_topological(self.VT,self.dim,self.ct.find(PCM))
        self.law=PhaseLaw.from_config(mats['pcm'],ph)
        f=lambda t:self.law.fraction(t,ufl.min_value,ufl.max_value)
        h=lambda t:self.law.enthalpy(t,self.Tref,ufl.min_value,ufl.max_value)
        self.f=f(self.T)
        self.rho=float(mats['pcm']['reference_density_kg_m3'])
        kp=float(mats['pcm']['solid_k_W_mK'])+(float(mats['pcm']['liquid_k_W_mK'])-float(mats['pcm']['solid_k_W_mK']))*self.f
        self.hs={PCM:self.rho*h(self.T)}
        hs0={PCM:self.rho*h(self.T0)}
        self.ks={PCM:kp*ufl.Identity(3)}
        for i,key in [(BATTERY,'battery'),(ENCLOSURE,'enclosure')]:
            if i not in self.region_ids:
                continue
            mat=mats[key]
            C=float(mat['density_kg_m3'])*float(mat['cp_J_kgK'])
            self.hs[i]=C*(self.T-self.Tref)
            hs0[i]=C*(self.T0-self.Tref)
            K=np.asarray(mat['conductivity_W_mK'],dtype=float)
            if K.ndim==0:
                K=np.eye(3)*float(K)
            if K.shape!=(3,3):
                raise ValueError('conductivity requires scalar or 3x3 tensor')
            self.ks[i]=ufl.as_matrix(K.tolist())
        if self.flow_enabled:
            self.setup_flow(mats['pcm'],ph,th,n['flow'])
        else:
            self.u0=fem.Function(self.Vout)
        v=ufl.TestFunction(self.VT)
        F=sum(((self.hs[i]-hs0[i])/self.dt*v+ufl.inner(self.ks[i]*ufl.grad(self.T),ufl.grad(v)))*self.dx(i) for i in self.region_ids)
        F+=self.h_ext*(self.T-self.ambient)*v*self.ds(EXTERIOR)-self.heat_power*v*self.dx(BATTERY)
        if self.flow_enabled:
            # Integration by parts of div(rho*u*h), zero normal flux on PCM boundary.
            F-=ufl.dot(self.u0,ufl.grad(v))*self.hs[PCM]*self.dx(PCM)
            # Optional streamline diffusion (not full SUPG); zero for constant test.
            # Characteristic diffusion time h/(2|u|), with a small zero-speed regularizer.
            coeff=float(n['heat']['streamline_diffusion'])
            if coeff:
                tau=coeff*ufl.CellDiameter(d)/(2*ufl.sqrt(ufl.dot(self.u0,self.u0)+1e-20))
                F+=tau*ufl.dot(self.u0,ufl.grad(v))*ufl.dot(self.u0,ufl.grad(self.hs[PCM]))*self.dx(PCM)
        stage(self.comm, 'Compiling nonlinear thermal residual and Jacobian')
        opt=n['heat']
        self.heat=NonlinearProblem(F,self.T,petsc_options_prefix='pcm_heat_',petsc_options={
            'snes_type':'newtonls','snes_linesearch_type':'bt','snes_rtol':float(opt['snes_rtol']),
            'snes_atol':float(opt['snes_atol']),'snes_stol':0.0,'snes_max_it':int(opt['snes_max_it']),
            'ksp_type':'gmres','pc_type':'bjacobi','sub_pc_type':'ilu','ksp_rtol':float(opt['ksp_rtol']),
            'ksp_max_it':int(opt.get('ksp_max_it',1000))})
        stage(self.comm, 'Compiling energy and flow diagnostics')
        self.energy_forms={i:fem.form(self.hs[i]*self.dx(i)) for i in self.region_ids}
        self.loss_form=fem.form(self.h_ext*(self.T-self.ambient)*self.ds(EXTERIOR))
        self.fraction_form=fem.form(self.f*self.dx(PCM))
        self.battery_mean=fem.form(self.T*self.dx(BATTERY))
        self.div_form=fem.form(ufl.div(self.u0)**2*self.dx(PCM))
        self.u2_form=fem.form(ufl.inner(self.u0,self.u0)*self.dx(PCM))

    def set_step_power(self,t,dt):
        """Use the time-step average of the prescribed heat input."""
        # Piecewise-linear power integrated exactly over each accepted step,
        # with endpoint values held outside the supplied history.
        if hasattr(self,'power_history'):
            times, watts=self.power_history.T
            knots=np.r_[t,times[(times>t)&(times<t+dt)],t+dt]
            vals=np.interp(knots,times,watts)
            self.power=float(np.sum(np.diff(knots)*(vals[:-1]+vals[1:])*0.5)/dt)
        self.heat_power.value=S(self.power/self.volumes[BATTERY])

    def scalar(self, expr):
        return float(self.comm.allreduce(fem.assemble_scalar(fem.form(expr)),op=MPI.SUM))
    def assembled(self,form):
        return float(self.comm.allreduce(fem.assemble_scalar(form),op=MPI.SUM))
    def energy(self):
        return {i:self.assembled(f) for i,f in self.energy_forms.items()}

    def setup_flow(self, pcm, ph, thermal, opts):
        """Assemble the mixed velocity-pressure system on the PCM region."""
        d=self.mesh
        c=self.comm
        ev=element('Lagrange',d.basix_cell(),2,shape=(3,))
        ep=element('Lagrange',d.basix_cell(),1)
        W=fem.functionspace(d,mixed_element([ev,ep]))
        self.W=W
        stage(c, 'Collapsing Taylor–Hood subspaces')
        Wv, Wp = W.sub(0), W.sub(1)
        V, vmaps = Wv.collapse()
        Q, pmaps = Wp.collapse()
        self.w=fem.Function(W)
        self.u0=fem.Function(V)
        self.p=fem.Function(Q)
        self.vmap = collapse_map(vmaps, self.u0.x.array.size, self.w.x.array.size, 'velocity')
        self.pmap = collapse_map(pmaps, self.p.x.array.size, self.w.x.array.size, 'pressure')
        combined = np.concatenate((self.vmap, self.pmap))
        if not np.array_equal(np.sort(combined), np.arange(self.w.x.array.size)):
            raise RuntimeError('Mixed-space collapse maps do not partition the parent vector')
        stage(c, 'Classifying physically active PCM unknowns by global cell support')
        # Use owned cells as the authoritative material support; gather global
        # parent scalar IDs so ghost copies cannot disagree with their owners.
        dm=W.dofmap
        im=dm.index_map
        if dm.index_map_bs!=1:
            raise RuntimeError('Expected scalar mixed DOF layout')
        owned=im.size_local
        nlocal=owned+im.num_ghosts
        gids=im.local_to_global(np.arange(nlocal,dtype=np.int32))
        nc=d.topology.index_map(self.dim).size_local
        def support(cells):
            chunks=[dm.cell_dofs(int(i)) for i in cells if i<nc]
            local=union_ids(chunks)
            return union_ids(c.allgather(gids[local]))
        active=support(self.ct.find(PCM))
        solid=support(np.concatenate([self.ct.find(i) for i in self.region_ids if i!=PCM]))
        # Exterior and interface no-slip constraints in parent scalar numbering.
        wall_facets=np.unique(np.concatenate([self.ft.find(i) for i in (EXTERIOR,BATTERY_INTERFACE,ENCLOSURE_INTERFACE)])).astype(np.int32)
        wall_pairs=fem.locate_dofs_topological((Wv,V),self.dim-1,wall_facets)
        wall_parent=np.asarray(wall_pairs[0],dtype=np.int32)
        if not np.array_equal(self.vmap[np.asarray(wall_pairs[1],dtype=np.int32)],wall_parent):
            raise RuntimeError('Wall DOF correspondence invalid')
        wall=union_ids(c.allgather(gids[wall_parent]))
        active_p=union_ids(c.allgather(gids[self.pmap[np.isin(gids[self.pmap],active)]]))
        if not active_p.size:
            raise RuntimeError('No active PCM pressure DOFs')
        gauge=int(active_p.min())
        free,self.fixed_flow_dofs=classify_local(gids,self.vmap,self.pmap,active,solid,wall,gauge)
        # Every active pressure equation except the single gauge is retained.
        free_owned=free[free<owned]
        fv=int(np.isin(free_owned,self.vmap).sum())
        fp=int(np.isin(free_owned,self.pmap).sum())
        counts=c.allreduce(np.array([fv,fp,owned-len(free_owned)],dtype=np.int64),op=MPI.SUM)
        if counts[0]==0 or counts[1]!=len(active_p)-1:
            raise RuntimeError(f'Invalid active DOF counts {counts}')
        stage(c,f'Active PCM velocity/pressure DOFs: {counts[0]}/{counts[1]}; eliminated parent DOFs: {counts[2]}; pressure gauge parent global ID {gauge}')
        u,p=ufl.TrialFunctions(W)
        v,q=ufl.TestFunctions(W)
        mu=float(pcm['viscosity_Pa_s'])
        beta=float(pcm['expansion_coefficient_K_inv'])
        tref=float(pcm['reference_temperature_K'])
        grav=ufl.as_vector(tuple(float(x) for x in thermal['gravity_m_s2']))
        drag=float(ph['mushy_zone_coefficient_kg_m3s'])*(1-self.f)**2/(self.f**3+float(ph['regularization_epsilon']))
        # Skew-symmetric linearized convection, with previous advecting velocity.
        adv=0.5*self.rho*(ufl.inner(ufl.dot(ufl.grad(u),self.u0),v)-ufl.inner(ufl.dot(ufl.grad(v),self.u0),u))
        a=(self.rho/self.dt*ufl.inner(u,v)+2*mu*ufl.inner(ufl.sym(ufl.grad(u)),ufl.sym(ufl.grad(v)))+adv+drag*ufl.inner(u,v)-p*ufl.div(v)-q*ufl.div(u))*self.dx(PCM)
        # Only PCM terms are assembled; inactive parent rows and columns
        # are omitted from the reduced system, not regularized.
        L=(self.rho/self.dt*ufl.inner(self.u0,v)-self.rho*beta*(self.T-tref)*ufl.dot(grav,v))*self.dx(PCM)
        stage(c, 'Compiling momentum forms for restricted PETSc solve')
        self.flow=FlowLinearSolver(a,L,self.w,free,self.vmap,self.pmap,opts)
        self.flow_method='restricted_'+opts['linear_solver']

    def advance_flow(self):
        """Solve and check the linear system before committing the new velocity."""
        if not self.flow_enabled:
            return 0
        iterations=self.flow.solve()
        self.flow_method=self.flow.method
        self.w.x.scatter_forward()
        if not self.comm.allreduce(bool(np.isfinite(self.w.x.array).all()),op=MPI.LAND):
            raise RuntimeError('Nonfinite flow after checked linear solve')
        fixed=self.w.x.array[self.fixed_flow_dofs]
        if not self.comm.allreduce(bool(np.all(np.abs(fixed)<=1e-10)),op=MPI.LAND):
            raise RuntimeError('Nonzero constrained flow DOFs')
        return iterations

    def accept_flow(self):
        if self.flow_enabled:
            self.u0.x.array[:]=self.w.x.array[self.vmap]
            self.u0.x.scatter_forward()
            self.p.x.array[:]=self.w.x.array[self.pmap]
            self.p.x.scatter_forward()

    def output_fields(self, writer, t):
        self.uout.interpolate(self.u0)
        self.uout.x.scatter_forward()
        if self.flow_enabled:
            self.pout.interpolate(self.p)
            self.pout.x.scatter_forward()
        self.fout.x.array[:]=self.law.fraction(self.T.x.array,np.minimum,np.maximum)
        self.fout.x.scatter_forward()
        for func in (self.T,self.uout,self.pout,self.fout):
            writer.write_function(func,t)

    def metrics(self):
        b=self.T.x.array[self.battery_dofs]
        mx=self.comm.allreduce(float(b.max()) if b.size else -math.inf,op=MPI.MAX)
        mn=self.comm.allreduce(float(b.min()) if b.size else math.inf,op=MPI.MIN)
        uu=self.u0.x.array.reshape(-1,3)
        maxu=self.comm.allreduce(float(np.linalg.norm(uu,axis=1).max()) if uu.size else 0.,op=MPI.MAX)
        return dict(battery_Tmax_K=mx,battery_Tmin_K=mn,battery_Tmean_K=self.assembled(self.battery_mean)/self.volumes[BATTERY],
                    pcm_liquid_fraction=self.assembled(self.fraction_form)/self.volumes[PCM],velocity_nodal_max_m_s=maxu,
                    velocity_rms_m_s=math.sqrt(max(0.,self.assembled(self.u2_form)/self.volumes[PCM])),
                    divergence_rms_s_inv=math.sqrt(max(0.,self.assembled(self.div_form)/self.volumes[PCM])))


def run(data,cfg,out):
    start=time.monotonic()
    data.mesh.topology.create_entities(0)
    data.mesh.topology.create_connectivity(2,0)
    m=Model(data,cfg)
    comm=m.comm
    root=comm.rank==0
    sim=cfg['simulation']
    n=cfg['numerics']
    stage(comm,'All forms and spaces initialized')
    stop=float(sim['duration_s'])
    output=float(sim['output_interval_s'])
    nominal=float(sim['timestep_s'])
    dt=nominal
    if min(stop,output,nominal,float(sim['min_timestep_s']))<=0 or float(sim['max_timestep_s'])<float(sim['min_timestep_s']):
        raise ValueError('Invalid time settings')
    if not 0<float(sim['shrink_factor'])<1 or float(sim['growth_factor'])<1:
        raise ValueError('Invalid adaptive factors')
    if root:
        info={'ranks':comm.size,'cells':m.mesh.topology.index_map(3).size_global,'vertices':m.mesh.topology.index_map(0).size_global,'volume_m3':m.volumes,'exterior_area_m2':m.area,'initial_power_W':m.power,'flow_solver':getattr(m,'flow_method','disabled')}
        print(json.dumps(info,indent=2),flush=True)
        (out/'mesh_summary.json').write_text(json.dumps(info,indent=2))
    initial=m.energy()
    energies=initial.copy()
    total_loss=0.
    total_in=0.
    t=0.
    target=min(output,stop)
    step=0
    rejected=0
    first_cross=None
    balance=0.
    fcsv=(out/'history.csv').open('w',newline='') if root else None
    writer=None
    def record(t,dt,ni,ki,e,loss,balance,step_error):
        nonlocal writer,first_cross
        row=dict(step=step,time_s=t,dt_s=dt,heat_snes_iterations=ni,flow_ksp_iterations=ki,flow_solver=getattr(m,'flow_method','disabled'),
                 flow_scaled_relative_residual=getattr(getattr(m,'flow',None),'last_relative_residual',None),
                 flow_original_absolute_residual=getattr(getattr(m,'flow',None),'last_original_residual',None),rejected_total=rejected,**m.metrics(),
                 battery_energy_J=e.get(BATTERY,0)-initial.get(BATTERY,0),pcm_energy_J=e.get(PCM,0)-initial.get(PCM,0),enclosure_energy_J=e.get(ENCLOSURE,0)-initial.get(ENCLOSURE,0),
                 heat_rejection_W=loss,applied_power_W=m.power,input_energy_J=total_in,rejected_heat_J=total_loss,energy_error_J=balance,step_energy_error_J=step_error)
        row['energy_error_fraction']=balance/max(abs(total_in),abs(total_loss),abs(sum(e.values())-sum(initial.values())),1e-12)
        if first_cross is None and row['battery_Tmax_K']>=cfg['thermal']['operating_temperature_limit_K']:
            first_cross=t
        if root:
            if writer is None:
                writer=csv.DictWriter(fcsv,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            fcsv.flush()
        return row
    try:
        stage(comm,'Writing mesh and initial XDMF fields')
        with collective_writer(comm,out/'fields.xdmf') as xdmf:
            xdmf.write_mesh(m.mesh)
            m.ct.name='material_id'
            m.ft.name='boundary_id'
            xdmf.write_meshtags(m.ct,m.mesh.geometry)
            xdmf.write_meshtags(m.ft,m.mesh.geometry)
            m.output_fields(xdmf,0.)
            record(0.,0.,0,0,initial,m.assembled(m.loss_form),0.,0.)
            stage(comm,'Initial fields and history written; starting time integration')
            while t<stop-1e-9:
                trial=min(dt,target-t,stop-t)
                m.dt.value=S(trial)
                m.set_step_power(t,trial)
                m.T.x.array[:]=m.T0.x.array
                m.T.x.scatter_forward()
                if m.flow_enabled:
                    wbackup=m.w.x.array.copy()
                fail=None
                ni=0
                ki=0
                step_start=time.monotonic()
                try:
                    if step==0:
                        stage(comm,f'First thermal solve, dt={trial:g} s')
                    m.heat.solve()
                    ni=int(m.heat.solver.getIterationNumber())
                    reason=m.heat.solver.getConvergedReason()
                    reasons=comm.allgather(int(reason))
                    accepted=(PETSc.SNES.ConvergedReason.CONVERGED_FNORM_ABS, PETSc.SNES.ConvergedReason.CONVERGED_FNORM_RELATIVE)
                    if any(r not in accepted for r in reasons):
                        raise StepRejected(f'Heat SNES reasons={reasons}, residual={m.heat.solver.getFunctionNorm():.6g}')
                    m.T.x.scatter_forward()
                    if not comm.allreduce(bool(np.isfinite(m.T.x.array).all()),op=MPI.LAND):
                        raise StepRejected('Nonfinite temperature')
                    newe=m.energy()
                    loss=m.assembled(m.loss_form)
                    de=sum(newe.values())-sum(energies.values())
                    err=de+trial*(loss-m.power)
                    tol=float(n['energy_step_atol_J'])+float(n['energy_step_rtol'])*max(abs(de),abs(trial*loss),abs(trial*m.power))
                    if not math.isfinite(err) or abs(err)>tol:
                        raise StepRejected(f'Energy residual {err:.6g} J exceeds {tol:.6g} J')
                    if step==0:
                        stage(comm,'First momentum solve')
                    ki=m.advance_flow()
                except StepRejected as ex:
                    fail=str(ex)
                # All ranks agree on acceptance/rejection before updating history.
                reasons=comm.allgather(fail)
                fail=next((r for r in reasons if r is not None),None)
                if fail is not None:
                    m.T.x.array[:]=m.T0.x.array
                    m.T.x.scatter_forward()
                    if m.flow_enabled:
                        m.w.x.array[:]=wbackup
                        m.w.x.scatter_forward()
                    rejected+=1
                    dt=trial*float(sim['shrink_factor'])
                    if root:
                        print(f'REJECT t={t:.6g} dt={trial:.6g}: {fail}',flush=True)
                    if not sim['adaptive'] or dt<float(sim['min_timestep_s'])-1e-12:
                        raise RuntimeError(f'Time step failed at t={t}: {fail}')
                    continue
                m.accept_flow()
                m.T0.x.array[:]=m.T.x.array
                m.T0.x.scatter_forward()
                energies=newe
                t+=trial
                step+=1
                total_in+=trial*m.power
                total_loss+=trial*loss
                balance=sum(energies.values())-sum(initial.values())+total_loss-total_in
                row=record(t,trial,ni,ki,energies,loss,balance,err)
                if root:
                    print(f"ACCEPT {step} t={t:.6g} dt={trial:.6g} SNES={ni} KSP={ki} Tmax={row['battery_Tmax_K']:.5f} f={row['pcm_liquid_fraction']:.5f} energy={balance:.3e} J wall={time.monotonic()-step_start:.2f}s elapsed={time.monotonic()-start:.1f}s",flush=True)
                if t>=target-1e-8:
                    m.output_fields(xdmf,t)
                    target=min(stop,target+output)
                if sim['adaptive']:
                    dt=min(float(sim['max_timestep_s']),max(float(sim['min_timestep_s']),trial*float(sim['growth_factor'])))
                else:
                    dt=nominal
        if root:
            summary={'status':'complete','accepted_steps':step,'rejected_steps':rejected,'final_time_s':t,'final_energy_error_J':balance,'flow_solver':getattr(m,'flow_method','disabled'),'threshold_first_sample_s':first_cross,'threshold_right_censored':first_cross is None}
            (out/'summary.json').write_text(json.dumps(summary,indent=2))
            print('PCM COMPLETE',json.dumps(summary),flush=True)
    finally:
        if fcsv:
            fcsv.close()
