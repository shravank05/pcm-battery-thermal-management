#!/usr/bin/env python3
"""Analytical slab and Faden cavity benchmarks using the shared phase law and flow solver.
Dirichlet boundary flux is evaluated from assembled unconstrained FEM reactions.
"""
import argparse, csv, json, math, sys, time, traceback, shutil
from pathlib import Path
import numpy as np
import yaml
import ufl
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, io, geometry
from dolfinx.io import gmsh as dgmsh
from dolfinx.fem.petsc import NonlinearProblem, assemble_vector
from src.solver import Model, collective_writer, S
from src.geometry import PCM, ENCLOSURE
from src.materials import PhaseLaw
from src.partitioning import geometric_partitioner
from itertools import product, permutations

def make_mesh(path, kind, n):
    if kind == 'faden':
        x=np.linspace(0,.04,n+1)
        y=z=np.r_[-.001,np.linspace(0,.04,n+1),.041]
    else:
        x=np.linspace(0,.04,n+1)
        y=z=np.linspace(0,.002,3)
    nx,ny,nz=len(x),len(y),len(z)
    pts=np.array(list(product(x,y,z)))
    def node(i,j,k):
        return (i*ny+j)*nz+k+1
    tets=[]
    faces={}
    for i,j,k in product(range(nx-1),range(ny-1),range(nz-1)):
        tag=3 if kind=='faden' and (j in (0,ny-2) or k in (0,nz-2)) else 2
        for perm in permutations(range(3)):
            v=np.array([i,j,k])
            ids=[node(*v)]
            for axis in perm:
                v[axis]+=1
                ids.append(node(*v))
            a,b,c,d=ids
            if np.linalg.det(pts[np.array([b,c,d])-1]-pts[a-1])<0:
                ids[1],ids[2]=ids[2],ids[1]
            tets.append((tag,ids))
            for skip in range(4):
                f=tuple(sorted(ids[:skip]+ids[skip+1:]))
                if f not in faces:
                    faces[f]=(tag,False)
                else:
                    old,used=faces[f]
                    if used:
                        raise ValueError('nonmanifold face')
                    faces[f]=(13 if old!=tag else 0,True)
    surf=[(tag if used else 11,f) for f,(tag,used) in faces.items() if not used or tag==13]
    with Path(path).open('w') as o:
        o.write('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n')
        o.write('$PhysicalNames\n'+('4\n3 2 "pcm"\n3 3 "acrylic"\n2 11 "outer"\n2 13 "pcm_wall"\n' if kind=='faden' else '2\n3 2 "pcm"\n2 11 "outer"\n')+'$EndPhysicalNames\n')
        o.write(f'$Nodes\n{len(pts)}\n')
        for i,(a,b,c) in enumerate(pts,1):
            o.write(f'{i} {a:.16g} {b:.16g} {c:.16g}\n')
        o.write(f'$EndNodes\n$Elements\n{len(surf)+len(tets)}\n')
        for i,(tag,ids) in enumerate(surf+tets,1):
            o.write(f'{i} {2 if len(ids)==3 else 4} 2 {tag} {tag} '+ ' '.join(map(str,ids))+'\n')
        o.write('$EndElements\n')
    return len(tets)


def analytic_lambda(cp, latent, delta):
    ste=cp*delta/latent
    lo,hi=0.,2.
    for _ in range(80):
        v=(lo+hi)/2
        if math.sqrt(math.pi)*v*math.exp(v*v)*math.erf(v)<ste:
            lo=v
        else:
            hi=v
    return (lo+hi)/2

def benchmark(data,cfg,args,out):
    comm=data.mesh.comm
    root=comm.rank==0
    # Reuse the unchanged production momentum, diagnostics and phase law.
    m=object.__new__(Model)
    m.mesh=d=data.mesh
    m.comm=comm
    m.ct=data.cell_tags
    m.ft=data.facet_tags
    m.dim=3
    m.cfg=cfg
    d.topology.create_entities(0)
    d.topology.create_connectivity(2,0)
    d.topology.create_connectivity(2,3)
    d.topology.create_connectivity(3,2)
    n=cfg['numerics']
    pcm=cfg['materials']['pcm'].copy()
    ph=cfg['physics']['phase_change'].copy()
    kind=args.kind
    faden=kind=='faden'
    m.flow_enabled=faden
    m.Tref=298.15 if faden or kind=='sensible' else 301.15
    hot=308.15 if faden else m.Tref+10.
    cold=m.Tref
    if not faden:
        # One-phase Stefan: solid initially at the sharp-interface melting
        # temperature, regularization starts there and extends upward.
        pcm.update(melting_temperature_K=m.Tref+args.width/2,
                   solid_cp_J_kgK=2240.,liquid_cp_J_kgK=2240.,
                   solid_k_W_mK=.15,liquid_k_W_mK=.15)
        ph['melting_interval_K']=args.width
        if kind=='sensible':
            pcm['latent_heat_J_kg']=0.
    m.dt=fem.Constant(d,S(args.dt))
    m.dx=ufl.Measure('dx',domain=d,subdomain_data=m.ct,metadata={'quadrature_degree':int(n['quadrature_degree'])})
    m.volumes={i:m.scalar(1*m.dx(i)) for i in (PCM,ENCLOSURE)}
    m.region_ids=[i for i,v in m.volumes.items() if v>0]
    if abs(m.volumes[PCM]-(.04**3 if faden else .04*.002**2))>1e-11:
        raise RuntimeError(f'Unexpected PCM volume {m.volumes}')
    if faden and abs(m.volumes[ENCLOSURE]-.04*(.042**2-.04**2))>1e-11:
        raise RuntimeError(f'Unexpected acrylic volume {m.volumes}')
    m.VT=fem.functionspace(d,('Lagrange',1))
    m.T=fem.Function(m.VT,name='Temperature_K')
    m.T.x.array[:]=m.Tref
    m.T.x.scatter_forward()
    m.T0=fem.Function(m.VT)
    m.T0.x.array[:]=m.T.x.array
    m.T0.x.scatter_forward()
    m.Vout=fem.functionspace(d,('Lagrange',1,(3,)))
    m.uout=fem.Function(m.Vout,name='Velocity_m_s')
    m.fout=fem.Function(m.VT,name='Liquid_fraction_from_temperature')
    m.pout=fem.Function(m.VT,name='Pressure_Pa_relative')
    m.law=PhaseLaw.from_config(pcm,ph)
    m.rho=float(pcm['reference_density_kg_m3'])
    f=lambda T:m.law.fraction(T,ufl.min_value,ufl.max_value)
    h=lambda T:m.law.enthalpy(T,m.Tref,ufl.min_value,ufl.max_value)
    m.f=f(m.T)
    H=m.rho*h(m.T)
    H0=m.rho*h(m.T0)
    k=float(pcm['solid_k_W_mK'])+(float(pcm['liquid_k_W_mK'])-float(pcm['solid_k_W_mK']))*m.f
    if faden:
        thermal=cfg['thermal'].copy()
        thermal['gravity_m_s2']=[0.,-9.81,0.]
        m.setup_flow(pcm,ph,thermal,n['flow'])
    else:
        m.u0=fem.Function(m.Vout)
    v=ufl.TestFunction(m.VT)
    F=((H-H0)/m.dt*v+k*ufl.inner(ufl.grad(m.T),ufl.grad(v)))*m.dx(PCM)
    total_energy=H*m.dx(PCM)
    if faden:
        # Acrylic properties are engineering assumptions, not measured in Faden.
        C=1190.*1470.
        K=.19
        F+=(C*(m.T-m.T0)/m.dt*v+K*ufl.inner(ufl.grad(m.T),ufl.grad(v)))*m.dx(ENCLOSURE)
        total_energy+=C*(m.T-m.Tref)*m.dx(ENCLOSURE)
        F-=ufl.dot(m.u0,ufl.grad(v))*H*m.dx(PCM)
        coeff=float(n['heat']['streamline_diffusion'])
        if coeff:
            tau=coeff*ufl.CellDiameter(d)/(2*ufl.sqrt(ufl.dot(m.u0,m.u0)+1e-20))
            F+=tau*ufl.dot(m.u0,ufl.grad(v))*ufl.dot(m.u0,ufl.grad(H))*m.dx(PCM)
    hot_d=fem.locate_dofs_geometrical(m.VT,lambda x:np.isclose(x[0],0.,atol=1e-12))
    cold_d=fem.locate_dofs_geometrical(m.VT,lambda x:np.isclose(x[0],.04,atol=1e-12))
    bcs=[fem.dirichletbc(fem.Constant(d,S(hot)),hot_d,m.VT)]
    if kind!='stefan':
        bcs.append(fem.dirichletbc(fem.Constant(d,S(cold)),cold_d,m.VT))
    # No BC at the opposite face for Stefan; thermal penetration must be
    # small relative to the finite domain at the reported times.
    owned=m.VT.dofmap.index_map.size_local
    hot_owned=hot_d[hot_d<owned]
    cold_owned=cold_d[cold_d<owned] if kind!='stefan' else np.empty(0,dtype=np.int32)
    if comm.allreduce(len(hot_owned),op=MPI.SUM)==0:
        raise RuntimeError('Missing hot boundary')
    if kind!='stefan' and comm.allreduce(len(cold_owned),op=MPI.SUM)==0:
        raise RuntimeError('Missing cold boundary')
    opt=n['heat']
    problem=NonlinearProblem(F,m.T,bcs=bcs,petsc_options_prefix='pcm_bench_',petsc_options={
        'snes_type':'newtonls','snes_linesearch_type':'bt','snes_rtol':float(opt['snes_rtol']),
        'snes_atol':float(opt['snes_atol']),'snes_stol':0.,'snes_max_it':35,
        'ksp_type':'gmres','pc_type':'bjacobi','sub_pc_type':'ilu','ksp_rtol':float(opt['ksp_rtol']),'ksp_max_it':1000})
    raw=fem.form(F)
    energy=fem.form(total_energy)
    fraction=fem.form(m.f*m.dx(PCM))
    div=fem.form(ufl.div(m.u0)**2*m.dx(PCM))
    u2=fem.form(ufl.inner(m.u0,m.u0)*m.dx(PCM))
    alpha=.15/(m.rho*2240.)
    lam=analytic_lambda(2240.,pcm['latent_heat_J_kg'],hot-m.Tref) if kind=='stefan' else 0.
    # Sample native P2 velocity, not its P1 visualization interpolant.
    if faden:
        a=np.linspace(.0001,.0399,81)
        points=np.array([(x,y,.02) for y in a for x in a],dtype=d.geometry.x.dtype)
    else:
        points=np.array([(x,.001,.001) for x in np.linspace(.000001,.039999,401)],dtype=d.geometry.x.dtype)
    tree=geometry.bb_tree(d,3)
    hits=geometry.compute_colliding_cells(d,geometry.compute_collisions_points(tree,points),points)
    local_ids=[]
    local_cells=[]
    nc=d.topology.index_map(3).size_local
    for i in range(len(points)):
        candidates=hits.links(i)
        owned_cells=candidates[candidates<nc]
        if len(owned_cells):
            local_ids.append(i)
            local_cells.append(int(owned_cells[0]))
    local_ids=np.asarray(local_ids,dtype=np.int32)
    local_cells=np.asarray(local_cells,dtype=np.int32)
    def sample(t):
        if len(local_ids):
            T=m.T.eval(points[local_ids],local_cells).reshape(-1)
            U=m.u0.eval(points[local_ids],local_cells).reshape(-1,3)
            vals=np.column_stack((T,U))
        else:
            vals=np.empty((0,4))
        pieces=comm.gather((local_ids,vals),root=0)
        if root:
            a=np.full((len(points),4),np.nan)
            for ids,values in pieces:
                a[ids]=values
            if not np.isfinite(a).all():
                raise RuntimeError('Missing benchmark sample values')
            np.savez_compressed(out/f'sample_{round(t):05d}.npz',points_m=points,temperature_K=a[:,0],velocity_m_s=a[:,1:],
                                liquid_fraction=m.law.fraction(a[:,0],np.minimum,np.maximum),time_s=t)
    elapsed=time.monotonic()
    t=0.
    step=0
    reject=0
    dt=args.dt
    next_output=min(args.output,args.duration)
    E0=m.assembled(energy)
    E=E0
    Qin=0.
    maxerr=0.
    hist=(out/'history.csv').open('w',newline='') if root else None
    wr=None
    def record(t,dt,ni,qi,energy_error):
        nonlocal wr
        lf=m.assembled(fraction)/m.volumes[PCM]
        uv=m.u0.x.array.reshape(-1,3)
        umax=comm.allreduce(float(np.linalg.norm(uv,axis=1).max()) if len(uv) else 0.,op=MPI.MAX)
        row=dict(step=step,time_s=t,dt_s=dt,heat_snes_iterations=ni,flow_ksp_iterations=qi,
            pcm_liquid_fraction=lf,velocity_nodal_max_m_s=umax,
            velocity_rms_m_s=math.sqrt(max(0,m.assembled(u2)/m.volumes[PCM])),
            divergence_rms_s_inv=math.sqrt(max(0,m.assembled(div)/m.volumes[PCM])),
            energy_J=E-E0,net_dirichlet_heat_J=Qin,energy_error_J=energy_error,
            equivalent_melt_depth_m=.04*lf,stefan_exact_depth_m=2*lam*math.sqrt(alpha*t) if kind=='stefan' else '',
            rejected_total=reject)
        if root:
            if wr is None:
                wr=csv.DictWriter(hist,fieldnames=list(row))
                wr.writeheader()
            wr.writerow(row)
            hist.flush()
            print(f"ACCEPT {step} t={t:g} dt={dt:g} SNES={ni} f={lf:.6f} u={umax:.6g} energy={energy_error:.3e} elapsed={time.monotonic()-elapsed:.1f}s",flush=True)
    try:
        with collective_writer(comm,out/'fields.xdmf') as w:
            w.write_mesh(d)
            m.ct.name='material_id'
            m.ft.name='boundary_id'
            w.write_meshtags(m.ct,d.geometry)
            w.write_meshtags(m.ft,d.geometry)
            m.output_fields(w,0.)
            sample(0.)
            record(0.,0.,0,0,0.)
            while t<args.duration-1e-9:
                trial=min(dt,args.duration-t,next_output-t)
                m.dt.value=S(trial)
                m.T.x.array[:]=m.T0.x.array
                m.T.x.scatter_forward()
                problem.solve()
                ni=int(problem.solver.getIterationNumber())
                ok=problem.solver.getConvergedReason() in (PETSc.SNES.ConvergedReason.CONVERGED_FNORM_ABS,PETSc.SNES.ConvergedReason.CONVERGED_FNORM_RELATIVE)
                ok=comm.allreduce(bool(ok and np.isfinite(m.T.x.array).all()),op=MPI.LAND)
                if not ok:
                    reject+=1
                    dt=trial*.5
                    if root:
                        print(f'REJECT t={t:g} dt={trial:g}',flush=True)
                    if dt<args.dt/64:
                        raise RuntimeError('Thermal step failed')
                    continue
                m.T.x.scatter_forward()
                # Raw residual assembled before replacing Dirichlet rows.
                # Sum owned residual reactions; positive sign is heat into domain.
                rv=assemble_vector(raw)
                rv.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,mode=PETSc.ScatterMode.REVERSE)
                r=np.asarray(rv.getArray(readonly=True))
                flux=comm.allreduce(float(r[hot_owned].sum()+r[cold_owned].sum()),op=MPI.SUM)
                del r
                rv.destroy()
                newE=m.assembled(energy)
                err=(newE-E)-trial*flux
                if abs(err)>1e-6+1e-5*max(abs(newE-E),abs(trial*flux)):
                    raise RuntimeError(f'Unbalanced benchmark reaction energy: {err}')
                qi=m.advance_flow()
                m.accept_flow()
                m.T0.x.array[:]=m.T.x.array
                m.T0.x.scatter_forward()
                E=newE
                Qin+=trial*flux
                t+=trial
                step+=1
                balance=E-E0-Qin
                maxerr=max(maxerr,abs(balance))
                record(t,trial,ni,qi,balance)
                if t>=next_output-1e-8:
                    m.output_fields(w,t)
                    sample(t)
                    next_output=min(args.duration,next_output+args.output)
                dt=min(args.dt,trial*1.25)
        if root:
            summary=dict(status='complete',kind=kind,final_time_s=t,accepted_steps=step,rejected_steps=reject,
                         max_energy_error_J=maxerr,cells=d.topology.index_map(3).size_global,wall_s=time.monotonic()-elapsed,
                         pcm_volume_m3=m.volumes[PCM],acrylic_volume_m3=m.volumes[ENCLOSURE],
                         stefan_lambda=lam,alpha_m2_s=alpha,hot_K=hot,cold_K=cold,initial_K=m.Tref)
            (out/'summary.json').write_text(json.dumps(summary,indent=2))
    finally:
        if hist:
            hist.close()

def main():
    c=MPI.COMM_WORLD
    ap=argparse.ArgumentParser()
    ap.add_argument('--kind',choices=['sensible','stefan','faden'],required=True)
    ap.add_argument('--n',type=int,required=True)
    ap.add_argument('--dt',type=float,required=True)
    ap.add_argument('--width',type=float,default=.2)
    ap.add_argument('--duration',type=float,required=True)
    ap.add_argument('--output',type=float,required=True)
    ap.add_argument('--case',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    out=a.out.resolve()
    if c.rank==0:
        out.mkdir(parents=True,exist_ok=False)
        (out/'benchmark_config.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},indent=2))
        shutil.copy2(a.case, out/'reference_config.yaml')
        make_mesh(out/'mesh.msh',a.kind,a.n)
    c.barrier()
    cfg=yaml.safe_load(a.case.read_text())
    data=dgmsh.read_from_msh(str(out/'mesh.msh'),c,rank=0,gdim=3,partitioner=geometric_partitioner)
    benchmark(data,cfg,a,out)
if __name__=='__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        MPI.COMM_WORLD.Abort(1)
