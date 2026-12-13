"""Solve the restricted active PCM mixed system, without inactive equations.
All active pressure equations except the single reference gauge are retained.
"""
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem
from dolfinx.fem import petsc as fp


from .flow_utils import csr_row_max, csr_row_l2
from .flow_utils import reduced_indices


class FlowLinearSolver:
    def __init__(self, a, L, w, free, vmap, pmap, opts):
        self.comm=w.function_space.mesh.comm
        self.w=w
        self.opts=opts
        self.a=fem.form(a)
        self.L=fem.form(L)
        self.full_A=fp.create_matrix(self.a)
        self.full_b=None
        self.A=None
        self.b=None
        self.scaled=None
        self.ksp=None
        self.method=None
        self.parent_n=w.function_space.dofmap.index_map.size_local
        if w.function_space.dofmap.index_map_bs!=1:
            raise RuntimeError('Expected scalar mixed block size')
        self.free,self.vi,self.pi=reduced_indices(free,vmap,pmap,self.parent_n)
        self.n=len(self.free)
        self.freev=self.vi
        self.freep=self.pi
        lo,hi=self.full_A.getOwnershipRange()
        self.check(hi-lo==self.parent_n,'Parent matrix ownership differs from mixed DOF map')
        self.parent_lo=lo
        self.isfree=PETSc.IS().createGeneral((lo+self.free.astype(PETSc.IntType)).astype(PETSc.IntType),comm=self.comm)
        self.requested=opts['linear_solver']
        if self.requested=='auto':
            self.candidates=[k for k in ('mumps','superlu_dist') if PETSc.Sys.hasExternalPackage(k)]+['fieldsplit']
        else:
            self.candidates=[self.requested]
        self.log(f'Flow solver candidates: {self.candidates}; algebraic symmetric equilibration enabled')
        self.first=True
        self.last_relative_residual=None
        self.last_original_residual=None

    def log(self,msg):
        if self.comm.rank==0:
            print('[PCM flow] '+msg,flush=True)

    def check(self,cond,msg):
        if not self.comm.allreduce(bool(cond),op=MPI.LAND):
            raise RuntimeError(msg)

    def assemble(self):
        # Do not ask DOLFINx to insert constraint diagonals into a matrix with
        # PCM-only sparsity. Extract the actual free-free system instead.
        self.full_A.zeroEntries()
        fp.assemble_matrix(self.full_A,self.a)
        self.full_A.assemble()
        if self.full_b is None:
            self.full_b=fp.assemble_vector(self.L)
        else:
            with self.full_b.localForm() as local:
                local.set(0)
            fp.assemble_vector(self.full_b,self.L)
        self.full_b.ghostUpdate(addv=PETSc.InsertMode.ADD,mode=PETSc.ScatterMode.REVERSE)
        if self.A is None:
            ia,_,va=self.full_A.getValuesCSR()
            zeros=np.flatnonzero(csr_row_max(ia,va)==0)
            nfree=np.intersect1d(zeros,self.free).size
            counts=self.comm.allreduce(np.array([len(zeros)-nfree,nfree],dtype=np.int64),op=MPI.SUM)
            self.log(f'Unconstrained parent matrix: zero rows eliminated by physical constraints={counts[0]}; zero rows on retained DOFs={counts[1]}')
            if counts[1]:
                raise RuntimeError('Parent PCM form has zero rows on retained unknowns; check domain support/assembly')
            self.A=self.full_A.createSubMatrix(self.isfree,self.isfree)
            self.b=self.A.createVecLeft()
        else:
            self.A=self.full_A.createSubMatrix(self.isfree,self.isfree,submat=self.A)
        lo,hi=self.A.getOwnershipRange()
        self.check(hi-lo==self.n and self.b.getLocalSize()==self.n,'Reduced ownership differs from IS distribution')
        self.b.array[:]=self.full_b.array_r[self.free]

    def scale(self):
        A=self.A
        lo,hi=A.getOwnershipRange()
        self.check(hi-lo==self.n,'Matrix ownership differs from mixed DOF map')
        ia,ja,va=A.getValuesCSR()
        self.check(np.isfinite(va).all() and np.isfinite(self.b.array_r).all(),'Nonfinite assembled flow system')
        maxima=csr_row_max(ia,va)
        zero=np.flatnonzero(maxima==0)
        nz=self.comm.allreduce(len(zero),op=MPI.SUM)
        if nz:
            details={'rank':self.comm.rank,'zero_velocity':int(np.intersect1d(zero,self.vi).size),'zero_pressure':int(np.intersect1d(zero,self.pi).size),'reduced_global_rows':(lo+zero[:16]).tolist(),'parent_global_rows':(self.parent_lo+self.free[zero[:16]].astype(np.int64)).tolist()}
            all_details=self.comm.gather(details,root=0)
            self.log(f'Zero-row diagnostics: {all_details}')
            raise RuntimeError(f'ACTIVE momentum system has {nz} exactly zero rows; refusing to remove active equations')
        diagonal=A.getDiagonal()
        diag=diagonal.array_r.copy()
        diagonal.destroy()
        self.check(np.all(diag[self.freev]>0),'Nonpositive unconstrained velocity diagonal')
        # x = D y, solve D A D y = D b. Dv = diag(Auu)^(-1/2),
        # Dp = 1 / || B Dv ||_2 for each free pressure row.
        D=A.createVecRight()
        D.set(1)
        D.array[self.freev]=1/np.sqrt(diag[self.freev])
        if self.scaled is None:
            self.scaled=A.copy()
        else:
            A.copy(result=self.scaled,structure=PETSc.Mat.Structure.SAME_NONZERO_PATTERN)
        self.scaled.diagonalScale(None,D)
        ii,_,vv=self.scaled.getValuesCSR()
        norms=csr_row_l2(ii,vv)
        self.check(np.all(norms[self.freep]>0) and np.isfinite(norms).all(),'Invalid pressure coupling norm')
        D.array[self.freep]=1/norms[self.freep]
        self.check(np.isfinite(D.array_r).all(),'Nonfinite algebraic scaling')
        P=A.createVecRight()
        P.set(1)
        P.array[self.freep]=D.array_r[self.freep]
        self.scaled.diagonalScale(D,P)
        P.destroy()
        rhs=A.createVecLeft()
        rhs.array[:]=self.b.array_r
        rhs.pointwiseMult(D,rhs)
        if self.first:
            counts=self.comm.allreduce(np.array([len(self.freev),len(self.freep),self.parent_n-self.n],dtype=np.int64),op=MPI.SUM)
            self.log(f'Restricted matrix {A.getSize()}, free velocity/pressure/eliminated={counts.tolist()}, zero rows={nz}')
        return D,rhs

    def create_ksp(self, method):
        k=PETSc.KSP().create(self.comm)
        k.setOptionsPrefix('pcm_flow_')
        opt={'ksp_rtol':float(self.opts['ksp_rtol']),'ksp_max_it':int(self.opts['ksp_max_it'])}
        if method=='fieldsplit':
            opt.update(ksp_type='fgmres',pc_type='fieldsplit',pc_fieldsplit_type='schur',pc_fieldsplit_schur_fact_type='full',pc_fieldsplit_schur_precondition='selfp',fieldsplit_velocity_ksp_type='preonly',fieldsplit_velocity_pc_type='bjacobi',fieldsplit_velocity_sub_pc_type='ilu',fieldsplit_pressure_ksp_type='gmres',fieldsplit_pressure_ksp_rtol=1e-2,fieldsplit_pressure_pc_type='jacobi',fieldsplit_pressure_ksp_max_it=100)
        else:
            opt.update(ksp_type='preonly',pc_type='lu')
            if method!='petsc':
                opt['pc_factor_mat_solver_type']=method
            if method=='mumps':
                # Use sequential AMD ordering for the MUMPS symbolic factorization.
                # Only ordering is sequential, not numerical factorization/solve.
                opt.update(mat_mumps_icntl_28=1,mat_mumps_icntl_7=0,mat_mumps_icntl_1=6,mat_mumps_icntl_2=6,mat_mumps_icntl_3=6,mat_mumps_icntl_4=1)
        k.setOperators(self.scaled)
        db=PETSc.Options(k.getOptionsPrefix())
        for key,val in opt.items():
            db[key]=val
        k.setFromOptions()
        k.setErrorIfNotConverged(False)
        if method=='fieldsplit':
            lo,_=self.A.getOwnershipRange()
            iv=PETSc.IS().createGeneral((lo+self.vi).astype(PETSc.IntType),comm=self.comm)
            ip=PETSc.IS().createGeneral((lo+self.pi).astype(PETSc.IntType),comm=self.comm)
            k.getPC().setFieldSplitIS(('velocity',iv),('pressure',ip))
            iv.destroy()
            ip.destroy()
        return k,list(opt)

    def failure_info(self,k,method,error):
        d={'rank':self.comm.rank,'exception':error,'ksp_reason':int(k.getConvergedReason())}
        try:
            d['pc_reason']=int(k.getPC().getFailedReason())
        except Exception as exc:
            d['pc_diagnostic']=str(exc)
        if method=='mumps':
            try:
                factor=k.getPC().getFactorMatrix()
                d['mumps_infog1']=factor.getMumpsInfog(1)
                d['mumps_infog2']=factor.getMumpsInfog(2)
            except Exception as exc:
                d['mumps_diagnostic']=str(exc)
        return self.comm.allgather(d)

    def solve(self):
        self.assemble()
        D,rhs=self.scale()
        x=self.A.createVecRight()
        r=self.A.createVecLeft()
        y=self.A.createVecRight()
        try:
            methods=([self.method] if self.method else [])+[m for m in self.candidates if m!=self.method]
            for method in methods:
                if self.ksp is None or self.method!=method:
                    if self.ksp is not None:
                        self.ksp.destroy()
                    self.ksp,keys=self.create_ksp(method)
                    self.method=method
                else:
                    keys=[]
                k=self.ksp
                k.setOperators(self.scaled)
                y.set(0)
                error=None
                if self.first or keys:
                    self.log(f'Solving with {method}')
                try:
                    k.solve(rhs,y)
                except PETSc.Error as exc:
                    error=str(exc)
                finally:
                    if keys:
                        db=PETSc.Options(k.getOptionsPrefix())
                        for key in keys:
                            del db[key]
                failed=self.comm.allreduce(error is not None or k.getConvergedReason()<=0,op=MPI.LOR)
                if not failed:
                    x.pointwiseMult(D,y)
                    self.A.mult(x,r)
                    r.axpy(-1,self.b)
                    original=r.norm()
                    r.pointwiseMult(D,r)
                    rel=r.norm()/max(rhs.norm(),1e-30)
                    finite=self.comm.allreduce(bool(np.isfinite(x.array_r).all()),op=MPI.LAND)
                    if finite and np.isfinite(rel) and rel<=max(10*float(self.opts['ksp_rtol']),1e-12):
                        self.w.x.array[:]=0
                        self.w.x.array[self.free]=x.array_r
                        self.w.x.scatter_forward()
                        if self.first:
                            # Check the reduced result against independently reconstructed
                            # parent equations, ignoring constrained reaction rows.
                            xp=self.full_A.createVecRight()
                            rp=self.full_A.createVecLeft()
                            try:
                                xp.array[:]=self.w.x.array[:self.parent_n]
                                self.full_A.mult(xp,rp)
                                rr=rp.array_r[self.free]-self.full_b.array_r[self.free]
                                local=float(np.vdot(rr,rr).real)
                                parent_res=np.sqrt(self.comm.allreduce(local,op=MPI.SUM))
                                # Original equations can be badly scaled; compare in the
                                # same equilibration norm as the accepted residual.
                                scaled_rr=D.array_r*rr
                                norm=np.sqrt(self.comm.allreduce(float(np.vdot(scaled_rr,scaled_rr).real),op=MPI.SUM))
                                parent_rel=norm/max(rhs.norm(),1e-30)
                                self.check(np.isfinite(parent_rel) and parent_rel<=max(10*float(self.opts['ksp_rtol']),1e-12), 'Reconstructed parent free-equation residual failed')
                                self.log(f'Parent free-equation check: scaled relative={parent_rel:.3e}, absolute={parent_res:.3e}')
                            finally:
                                xp.destroy()
                                rp.destroy()
                        if self.first or keys:
                            self.log(f'Accepted {method}: scaled true relative residual={rel:.3e}; original absolute residual={original:.3e}')
                        self.last_relative_residual=float(rel)
                        self.last_original_residual=float(original)
                        self.first=False
                        return int(k.getIterationNumber())
                    error=f'True residual check failed: scaled={rel:.6e}, original={original:.6e}, finite={finite}'
                info=self.failure_info(k,method,error)
                self.log(f'Failed {method}: {info}')
                k.destroy()
                self.ksp=None
                self.method=None
                # Do not try another factorization to conceal a reported rank defect.
                if any(i.get('mumps_infog1') in (-6,-10) for i in info):
                    raise RuntimeError('MUMPS reports structural/numerical singularity in the scaled mixed system; no pressure regularization applied')
            raise RuntimeError('No configured momentum solver passed the true residual check; see preceding diagnostics')
        finally:
            for obj in (D,rhs,x,r,y):
                obj.destroy()
