"""Deterministic primitive geometry for six underwater inspection environments.

The fixed farm net is an opaque effective surface; it does not model entanglement.
Coordinates are ENU, with the surface at zero and the seabed at -5 m.
"""
import math
import random
import xml.etree.ElementTree as ET


def add_biome(world: ET.Element, name: str, seed: int) -> None:
    """Append one seeded biome and its reachable mission goal to a worldbody."""
    if name not in {'farm', 'harbor', 'wind', 'wreck', 'reef', 'cave'}:
        raise ValueError(f'Unknown biome: {name}')
    rng = random.Random(seed)
    counter = 0

    def geom(kind, shape, pos, size, color, *, decorative=False, **extra):
        nonlocal counter
        counter += 1
        attrs = {'name': f'{kind}_{counter}', 'type': shape,
                     'pos': ' '.join(map(str, pos)), 'size': ' '.join(map(str, size)),
                     'rgba': color, 'group': '0'}
        if decorative:
            attrs.update(contype='0', conaffinity='0')
        attrs.update({k: str(v) for k, v in extra.items()})
        ET.SubElement(world, 'geom', attrs)

    def beam(kind, a, b, radius, color, decorative=False):
        nonlocal counter
        counter += 1
        attrs = {'name': f'{kind}_{counter}', 'type': 'capsule',
                     'fromto': ' '.join(map(str, (*a, *b))), 'size': str(radius),
                     'rgba': color, 'group': '0'}
        if decorative:
            attrs.update(contype='0', conaffinity='0')
        ET.SubElement(world, 'geom', attrs)

    steel = '.31 .34 .32 1'
    rope = '.55 .48 .31 1'
    def farm():
        phase = rng.uniform(0, 2 * math.pi)
        ys = [1.5 + .11 * math.sin(x * .22 + phase) for x in range(23)]
        for x in range(22):
            dy = ys[x + 1] - ys[x]
            angle = math.atan2(dy, 1.)
            quat = f"{math.cos(angle / 2)} 0 0 {math.sin(angle / 2)}"
            # Slight overlap maintains a continuous effective net at the joints.
            geom('net_j', 'box', (x + .5, (ys[x] + ys[x + 1]) / 2, -2.7),
                 (.502, .025, 1.8), '.19 .32 .27 .55', quat=quat)
            for z in (-1.1, -2, -3, -4.4):
                beam('net_line', (x, ys[x], z), (x + 1, ys[x + 1], z),
                     .025, rope, True)
        for x, y in enumerate(ys):
            beam('net_rib', (x, y, -4.5), (x, y, -.9), .025, rope, True)
            geom('float', 'sphere', (x, y, -.65 + rng.uniform(-.08, .08)),
                 (.19,), rng.choice(('.92 .56 .13 1', '.95 .72 .22 1',
                                      '.83 .35 .12 1')), decorative=True)
        for x in range(0, 22, 2):
            beam('net_diagonal', (x, ys[x] - .03, -4.4),
                 (x + 2, ys[x + 2] - .03, -1.1), .018, rope, True)
            beam('net_diagonal', (x, ys[x] - .03, -1.1),
                 (x + 2, ys[x + 2] - .03, -4.4), .018, rope, True)
        for x in (2, 7, 12, 17, 22):
            beam('cage_float', (x, ys[x], -.65), (x, 4.5, -.65), .12, '.18 .2 .18 1')
            beam('cage_rope', (x, 4.5, -.7), (x, 4.5, -4.4), .035, rope, True)
        beam('cage_float', (2, 4.5, -.65), (22, 4.5, -.65), .12, '.18 .2 .18 1')
    def harbor():
        for x in (2, 5, 8, 11, 14, 17, 20, 23):
            for y in (2.2, 5.5):
                geom('piling', 'cylinder', (x, y, -2.4), (.24, 2.4), steel)
                geom('piling_band', 'cylinder', (x, y, -1), (.27, .08), '.64 .48 .22 1', decorative=True)
        geom('dock', 'box', (12.5, 3.9, -.4), (11.5, 1.9, .22), '.34 .29 .22 1')
        for x in (4,10,16,22):
            geom('pier', 'box', (x,6.8,-.45), (.6,1.2,.18), '.37 .30 .23 1')
            for z in (-1.2,-1.6,-2):
                geom('fender', 'box', (x+rng.uniform(-.08,.08),2,z), (.34,.12,.15), rng.choice(('.92 .69 .12 1','.12 .13 .12 1')))
        for x in range(2, 24, 2):
            beam('dock_plank', (x, 2.1, -.17), (x, 5.7, -.17), .025, '.53 .45 .33 1', True)
        for y in (1.3, 3.1):
            beam('dock_funnel', (21, y, -3.2), (24, 2.2, -3.2), .12, '.8 .53 .12 1')
            geom('guide_light', 'sphere', (21,y,-3.2), (.14,), '.3 1 .65 1', decorative=True)
    def wind():
        for base in (4, 13, 22):
            for x in (base - 1, base + 1):
                for y in (2.2, 5.2):
                    beam('jacket_leg', (x, y, -4.8), (base + (x-base)*.65, 3.7+(y-3.7)*.65, -.4), .19, steel)
            for z in (-4.4, -2.8, -1.5):
                beam('jacket_brace', (base-1, 2.2, z), (base+1, 2.2, z+1.3), .09, steel)
                beam('jacket_brace', (base+1, 2.2, z), (base-1, 2.2, z+1.3), .09, steel)
            for y in (2.2, 5.2):
                for z in (-4.3, -2.8):
                    beam('jacket_side_brace', (base-1, y, z),
                         (base+1, y, z+1.25), .08, steel)
            geom('tower_sleeve', 'cylinder', (base,3.7,-1.1), (.65,.7), '.48 .48 .42 1')
            for x in (base-1,base+1):
                for y in (2.2,5.2):
                    geom('footing', 'cylinder', (x,y,-4.85), (.48,.14), '.35 .34 .3 1')
            for z in (-3.8,-2.2):
                beam('bolted_crossbar', (base-1,2.2,z), (base+1,2.2,z), .1, steel)
                for x in (base-.8,base,base+.8):
                    geom('bolt', 'sphere', (x,2.09,z), (.09,), '.68 .59 .4 1', decorative=True)
            for i in range(15):
                x, y = base+rng.uniform(-1.8, 1.8), rng.uniform(2.0, 6.5)
                geom('scour_rock', 'ellipsoid', (x, y, -4.82), (rng.uniform(.15,.4), .25, .16), '.3 .31 .28 1')
    def wreck():
        geom('wreck_hull', 'ellipsoid', (12, 4.3, -4.15), (6, 1.5, .65), '.31 .22 .17 1', euler='.12 0 .04')
        geom('wreck_deck', 'box', (12,4.3,-3.65), (4.6,1.15,.12), '.39 .29 .22 1', euler='.12 0 .04')
        for x in range(8, 17):
            beam('deck_plank', (x, 3.3, -3.48), (x+.8, 3.3, -3.48),
                 .035, '.52 .39 .26 1', True)
            beam('deck_plank', (x, 5.0, -3.28), (x+.8, 5.0, -3.28),
                 .035, '.46 .34 .24 1', True)
        for x in (9.5,10.8):
            for y in (3.6,4.8):
                beam('deckhouse_post', (x,y,-3.6), (x,y,-2.25), .1, steel)
        geom('deckhouse_roof', 'box', (10.15,4.2,-2.25), (.8,.75,.1), '.4 .31 .24 1')
        beam('mast', (13,4.3,-3.6), (13.5,4.3,-1.1), .1, steel)
        beam('rigging', (13.5,4.3,-1.2), (16,4.2,-3.5), .025, rope, True)
        beam('broken_rail', (14,3.1,-3.2), (16,3.1,-3.35), .06, steel)
        for x in range(7, 18):
            beam('wreck_rib', (x, 2.8, -4.2), (x, 3, -2.5+rng.uniform(-.4,.4)), .09, '.48 .29 .19 1')
        for i in range(45):
            geom('debris', 'box', (rng.uniform(2,24), rng.uniform(2,7), -4.8), (rng.uniform(.1,.45), .15, .1), '.38 .28 .2 1', decorative=True)
        geom('salvage', 'cylinder', (20, 1.8, -4.65), (.22, .25), '.78 .56 .16 1')
    def reef():
        for i in range(75):
            x, y = rng.uniform(-2, 26), rng.choice((-1,1))*rng.uniform(2,8)
            geom('rock', 'ellipsoid', (x,y,-4.65), (rng.uniform(.25,.75), rng.uniform(.25,.65), rng.uniform(.3,.7)), '.30 .34 .27 1')
            if i % 2 == 0:
                color = rng.choice(('.64 .34 .26 1','.64 .53 .28 1','.43 .36 .48 1'))
                beam('coral_trunk', (x,y,-4.25), (x,y,-3.75), .07, color, True)
                for dx in (-.35,0,.35):
                    tip = (x+dx, y, -3.45+rng.uniform(-.12,.12))
                    beam('coral_fan', (x,y,-3.9), tip, .035, color, True)
                    beam('coral_twig', tip, (tip[0]+dx*.35, y+.08, tip[2]+.16), .018, color, True)
    def cave():
        for x in range(-2, 26, 2):
            for y in (-3, -1.5, 0, 1.5, 3):
                geom('cave_ceiling', 'ellipsoid', (x, y, -.48),
                     (1.25, 1.2, .45 + rng.uniform(-.08, .08)), '.26 .29 .27 1')
            for side in (-1,1):
                beam('vault_arch', (x,side*3.5,-3), (x,side*2,-1.1), .22, '.34 .36 .32 1')
                beam('hanging_formation', (x+rng.uniform(-.5,.5),side*2,-1), (x,side*2,-1.7-rng.uniform(0,.5)), .13, '.4 .4 .35 1', True)
                beam('ceiling_crack', (x-.7,side*1.5,-1.02), (x+.7,side*1.8,-1.02), .025, '.12 .15 .14 1', True)
                y = side * rng.uniform(3.5, 4.2)
                geom('cave_wall', 'ellipsoid', (x,y,-2.8), (1.1, 1.1, 2.2), '.30 .32 .29 1')
                for j in range(3):
                    geom('cave_rock', 'ellipsoid', (x+rng.uniform(-.8,.8), y+side*rng.uniform(0,.6), -4.5), (.35,.4,.45), '.35 .35 .3 1')
    {'farm': farm, 'harbor': harbor, 'wind': wind, 'wreck': wreck, 'reef': reef, 'cave': cave}[name]()
    sites = {
        'farm': ('net_transect', (11, 0, -3.2)),
        'harbor': ('docking_mouth', (20, 0, -3.2)),
        'wind': ('brace_crosspoint', (13, 2.2, -3.75)),
        'wreck': ('salvage_target', (20, 1.8, -4.65)),
        'reef': ('reef_transect', (10, 0, -3.2)),
        'cave': ('cave_return', (0, 0, -3.2)),
    }
    site_name, position = sites[name]
    ET.SubElement(world, 'site', name=site_name,
                  pos=' '.join(map(str, position)), size='.05', rgba='0 0 0 0')
    ET.SubElement(world, 'site', name='mission_goal', pos='20 0 -3.2', size='.05', rgba='0 0 0 0')
