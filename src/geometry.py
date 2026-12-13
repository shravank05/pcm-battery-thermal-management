"""Gmsh OCC conformal nested geometry. All mesh coordinates are metres."""
import gmsh
from pathlib import Path
BATTERY, PCM, ENCLOSURE = 1, 2, 3
EXTERIOR, BATTERY_INTERFACE, ENCLOSURE_INTERFACE = 11, 12, 13


def generate(cfg, path):
    g, m = cfg['geometry'], cfg['mesh']
    def mm(key):
        return float(g[key])*1e-3
    kind = g['kind']
    h = mm('cell_height_mm')
    bot=mm('bottom_clearance_mm')
    top=mm('top_clearance_mm')
    shell=mm('enclosure_thickness_mm')
    gmsh.initialize()
    try:
        gmsh.model.add('battery_pcm')
        occ=gmsh.model.occ
        def cylinder(r,z,height):
            return occ.addCylinder(0,0,z,0,0,height,r)
        def box(wx,wy,z,height):
            return occ.addBox(-wx/2,-wy/2,z,wx,wy,height)
        if kind in ('annular','cylinder_in_box'):
            r=mm('cell_diameter_mm')/2
            battery=cylinder(r,0,h)
            if kind=='annular':
                R=r+mm('radial_clearance_mm')
                inner=cylinder(R,-bot,h+bot+top)
                outer=cylinder(R+shell,-bot-shell,h+bot+top+2*shell) if shell else None
            else:
                wx=mm('pcm_envelope_width_mm') if 'pcm_envelope_width_mm' in g else 2*r+2*mm('clearance_x_mm')
                wy=mm('pcm_envelope_depth_mm') if 'pcm_envelope_depth_mm' in g else 2*r+2*mm('clearance_y_mm')
                inner=box(wx,wy,-bot,h+bot+top)
                outer=box(wx+2*shell,wy+2*shell,-bot-shell,h+bot+top+2*shell) if shell else None
        elif kind=='prismatic':
            wx=mm('cell_width_mm')
            wy=mm('cell_depth_mm')
            battery=box(wx,wy,0,h)
            wx=mm('pcm_envelope_width_mm') if 'pcm_envelope_width_mm' in g else wx+2*mm('clearance_x_mm')
            wy=mm('pcm_envelope_depth_mm') if 'pcm_envelope_depth_mm' in g else wy+2*mm('clearance_y_mm')
            inner=box(wx,wy,-bot,h+bot+top)
            outer=box(wx+2*shell,wy+2*shell,-bot-shell,h+bot+top+2*shell) if shell else None
        else:
            raise ValueError(f'Unknown geometry: {kind}')
        inputs=[(3,inner),(3,battery)] if outer is None else [(3,outer),(3,inner),(3,battery)]
        _, maps=occ.fragment(inputs[:1],inputs[1:])
        occ.synchronize()
        sets=[{tag for dim,tag in group if dim==3} for group in maps]
        b=sets[-1]
        p=sets[-2]-b
        e=sets[0]-sets[1] if outer is not None else set()
        groups={BATTERY:b,PCM:p,ENCLOSURE:e}
        actual={tag for dim,tag in gmsh.model.getEntities(3)}
        if not b or not p or (outer is not None and not e) or b&p or b&e or p&e or b|p|e!=actual:
            raise RuntimeError(f'Unexpected fragmentation: {groups}, actual {actual}')
        for tag, volumes in groups.items():
            if volumes:
                gmsh.model.addPhysicalGroup(3,sorted(volumes),tag,{1:'battery',2:'pcm',3:'enclosure'}[tag])
        def surfaces(vs):
            return {abs(t) for d,t in gmsh.model.getBoundary([(3,v) for v in sorted(vs)],combined=True,oriented=False) if d==2}
        ext=surfaces(actual)
        bp=surfaces(b)&surfaces(p)
        pe=surfaces(p)&surfaces(e) if e else set()
        if not ext or not bp or (e and not pe) or ext&bp or ext&pe:
            raise RuntimeError('Invalid boundary partition')
        for tag,s in [(EXTERIOR,ext),(BATTERY_INTERFACE,bp),(ENCLOSURE_INTERFACE,pe)]:
            if s:
                gmsh.model.addPhysicalGroup(2,sorted(s),tag,{11:'exterior',12:'battery_pcm',13:'pcm_enclosure'}[tag])
        gmsh.option.setNumber('Mesh.MeshSizeMin',float(m['min_size_mm'])*1e-3)
        gmsh.option.setNumber('Mesh.MeshSizeMax',float(m['max_size_mm'])*1e-3)
        gmsh.option.setNumber('Mesh.MeshSizeFromCurvature',float(m.get('curvature_points',24)))
        gmsh.option.setNumber('Mesh.ElementOrder',1)
        gmsh.option.setNumber('General.NumThreads',int(m.get('threads',1)))
        gmsh.option.setNumber('Mesh.Optimize',int(m.get('optimize',True)))
        gmsh.model.mesh.generate(3)
        gmsh.write(str(Path(path)))
    finally:
        gmsh.finalize()
