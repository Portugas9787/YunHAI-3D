"""Map-bound, explicitly reviewed road identity; measured geometry stays intact.

The narrow current schema represents one monotone recorded outer chain and
whitelisted duplicate visits. Zero-cost semantic identities are NOT measured
spatial connectors. They split rendered paths, and navigation uses Dijkstra.
"""
from bisect import bisect_left, bisect_right
from collections import defaultdict
import hashlib
import heapq
import json
import math

from .channel_geometry import guidance_course_indices
from .confirmed_areas import ConfirmedArea


def geometry_fingerprint(graph):
    """Bind navigation-relevant raw fields without a circular metadata hash."""
    value = dict(nodes=[[n['id'], n['xy'], n.get('height'), n.get('source_id'),
                         n.get('walk_id'), n.get('sample_index'), n.get('time_s')]
                        for n in graph['nodes']],
                 edges=[[e['id'], e['source'], e['target'], e['kind'], e['cost'], e['path_relative_xy']]
                        for e in graph['edges']],
                 goal=graph['default_goal_node_id'], cell=graph['cell_width_new_map_units'],
                 snap=graph['config']['max_snap_distance'])
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def make_reviewed_channel_annotation(graph, *, channel_id, canonical_edge_ids,
                                     alias_edge_groups, original_goal_node_id, confirmation):
    annotation = dict(schema_version=1, channel_id=str(channel_id), station_axis=1,
                      geometry_sha256=geometry_fingerprint(graph),
                      original_goal_node_id=original_goal_node_id,
                      canonical_edge_ids=list(canonical_edge_ids),
                      alias_edge_groups=[dict(id=g['id'], edge_ids=list(g['edge_ids'])) for g in alias_edge_groups],
                      confirmation=dict(confirmation))
    ReviewedChannels(graph, annotation)
    return annotation


class ReviewedChannels:
    def __init__(self, graph, annotation=None):
        data = annotation if annotation is not None else graph['reviewed_channels']
        if (data.get('schema_version') != 1 or data.get('station_axis') != 1
                or data.get('confirmation', {}).get('kind') != 'user_explicit_same_passage'
                or not data.get('confirmation', {}).get('text')):
            raise ValueError('Reviewed road identity requires explicit user confirmation and supported schema.')
        if data.get('geometry_sha256') != geometry_fingerprint(graph):
            raise ValueError('Reviewed channel annotation does not match this raw map geometry.')
        self.goal = data['original_goal_node_id']
        self.id = data['channel_id']
        # This navigation layer belongs to the prepared immutable map session.
        # Own every retained mutable value and do not retain landmark arrays.
        self.nodes = {n['id']: dict(id=n['id'], xy=list(n['xy']),
                                    source_id=n.get('source_id'), walk_id=n.get('walk_id'))
                      for n in graph['nodes']}
        self.raw_edges = {e['id']: dict(id=e['id'], source=e['source'], target=e['target'],
                                        kind=e['kind'], cost=e['cost'],
                                        path_relative_xy=[list(p) for p in e['path_relative_xy']])
                          for e in graph['edges']}
        self.cell = float(graph['cell_width_new_map_units'])
        self.snap = float(graph['config']['max_snap_distance'])
        if self.goal != graph['default_goal_node_id'] or self.goal not in self.nodes:
            raise ValueError('Reviewed channel must preserve the original default goal.')
        self.canonical_ids = tuple(data['canonical_edge_ids'])
        canonical_nodes = self._chain(self.canonical_ids)
        self.points = [list(self.nodes[n]['xy']) for n in canonical_nodes]
        if any(b[1] <= a[1] for a, b in zip(self.points, self.points[1:])):
            raise ValueError('Canonical reviewed chain must increase monotonically along map Y.')
        self.arc = [0.]
        for ident in self.canonical_ids:
            self.arc.append(self.arc[-1]+self.raw_edges[ident]['cost'])
        self.ys = [p[1] for p in self.points]
        self.edge_groups = {e: 'canonical' for e in self.canonical_ids}
        self.alias_ids, alias_nodes = [], set()
        self.node_station = dict(zip(canonical_nodes, self.arc))
        for group in data['alias_edge_groups']:
            ids = tuple(group['edge_ids'])
            path_nodes = self._chain(ids)
            if not ids or any(e in self.edge_groups for e in ids):
                raise ValueError('Reviewed alias edge groups must be nonempty and disjoint.')
            values = [self.nodes[n]['xy'][1] for n in path_nodes]
            direction = 1 if values[-1] > values[0] else -1
            if any(direction*(b-a) <= 0 for a, b in zip(values, values[1:])):
                raise ValueError('A reviewed alias cannot fold back or cross a recorded gap.')
            for node, y in zip(path_nodes, values):
                self.node_station[node] = self.station(y)
            self.alias_ids.extend(ids); alias_nodes.update(path_nodes)
            self.edge_groups.update((e, str(group['id'])) for e in ids)
        if self.goal in self.node_station:
            raise ValueError('The original goal must remain outside reviewed channel aliases.')
        self.passage_match_edges = tuple(data.get('passage_match_edges', ()))
        if self.passage_match_edges:
            self._chain(self.passage_match_edges)
            groups = {self.edge_groups.get(ident) for ident in self.passage_match_edges}
            if len(groups) != 1 or groups.intersection({None, 'canonical'}):
                raise ValueError('The passage match boundary must be a continuous reviewed alias.')
        self.approaches = []
        merged_approaches = []
        for passage in data.get('approach_passages', ()):
            center = self._axis_chain(tuple(passage['representative']), passage['axis'])
            boundary = self._axis_chain(tuple(passage['other_visit']), passage['axis'])
            lower = max(center[0][0], boundary[0][0])
            upper = min(center[-1][1], boundary[-1][1])
            if lower >= upper:
                raise ValueError('A passage needs two overlapping recorded visits.')
            stations = {lower, upper}
            stations.update(row[0] for row in center+boundary if lower < row[0] < upper)
            if any(abs(self._at_axis(center, value)[2]-self._at_axis(boundary, value)[2]) > 4*self.cell
                   for value in stations):
                raise ValueError('Reviewed visits separate beyond the maximum passage width.')
            approach = (passage['axis'], lower, upper, center, boundary)
            self.approaches.append(approach)
            if passage.get('merge_parallel'):
                merged_approaches.append(approach)
        area_nodes = set(data.get('goal_area_nodes', ()))
        goal_xy = self.nodes[self.goal]['xy']
        if any(node not in self.nodes or node in self.node_station
               or math.dist(self.nodes[node]['xy'], goal_xy) > 3*self.cell
               for node in area_nodes):
            raise ValueError('Goal entrances must be recorded nodes inside the arrival area.')
        self.goal_nodes = {self.goal, *area_nodes}
        arrival = data.get('arrival_area')
        self.arrival_area = ConfirmedArea(arrival) if arrival is not None else None
        if self.arrival_area is not None:
            if not self.arrival_area.contains(goal_xy):
                raise ValueError('The reviewed arrival region must contain the destination.')
            self.goal_nodes = {node for node in self.goal_nodes if self.arrival_area.contains(self.nodes[node]['xy'])}
        self.coordinates = {n: list(v['xy']) for n, v in self.nodes.items()}
        self.adjacency = {n: [] for n in self.nodes}
        self.edges = {}
        self.merged_road_edges = {}
        self.merged_visits = {}
        self.merged_projections = {}
        self.merged_display_paths = []
        self.confirmed_areas = {}
        for approach in merged_approaches:
            self._merge_passage(approach)
        for edge in graph['edges']:
            if edge['id'] not in self.edge_groups and edge['id'] not in self.merged_projections:
                self._add(edge['id'], edge['source'], edge['target'], edge['cost'],
                          edge['kind'], [list(p) for p in edge['path_relative_xy']])
        # Split the actual outer polyline at every reviewed station. Its raw
        # cost and bends remain; no chord or averaged centerline is introduced.
        station_items = sorted((s, n) for n, s in self.node_station.items())
        self.stations, self.station_nodes = [], []
        raw_at = {s: n for n, s in zip(canonical_nodes, self.arc)}
        for s, _ in station_items:
            if self.stations and abs(s-self.stations[-1]) <= 1e-10:
                continue
            ident = raw_at.get(s, '__reviewed_station_'+str(len(self.stations)))
            self.stations.append(s); self.station_nodes.append(ident)
            self.coordinates[ident] = self.point(s); self.adjacency.setdefault(ident, [])
        for i, (a, b) in enumerate(zip(self.station_nodes, self.station_nodes[1:])):
            self._add('__reviewed_outer_'+str(i), a, b, self.stations[i+1]-self.stations[i],
                      'canonical', [self.coordinates[a], self.coordinates[b]])
        for node in sorted(alias_nodes):
            station_node = self.station_nodes[self._station_index(self.node_station[node])]
            self._add('__reviewed_alias_'+node, node, station_node, 0., 'reviewed_alias', [])
        for record in data.get('confirmed_areas', ()):
            self._add_area(record)
        self.costs, self.onward = dict.fromkeys(self.goal_nodes, 0.), {}
        pending = [(0., node) for node in sorted(self.goal_nodes)]
        while pending:
            cost, node = heapq.heappop(pending)
            if cost > self.costs[node]:
                continue
            for neighbor, weight, ident in self.adjacency[node]:
                value = cost+weight
                if value < self.costs.get(neighbor, math.inf):
                    self.costs[neighbor] = value; self.onward[neighbor] = (node, ident)
                    heapq.heappush(pending, (value, neighbor))

    def _add_area(self, record):
        ident = record['id']
        if not isinstance(ident, str) or not ident or ident in self.confirmed_areas:
            raise ValueError('Walkable areas need distinct nonempty identifiers.')
        area = ConfirmedArea(record['polygon_xy'])
        portals = tuple(record.get('portals', ()))
        if any(node not in self.nodes or not area.contains(self.coordinates[node]) for node in portals):
            raise ValueError('Area connections must be recorded positions inside the confirmed floor.')
        self.confirmed_areas[ident] = (area, portals)
        if not portals:
            return
        vertices = []
        for i, point in enumerate(area.points):
            node = f'__floor_{ident}_{i}'
            self.coordinates[node] = list(point)
            self.adjacency[node] = []
            vertices.append(node)
        candidates = tuple(dict.fromkeys((*portals, *vertices)))
        self.confirmed_areas[ident] = (area, candidates)
        for i, first in enumerate(candidates):
            for second in candidates[i+1:]:
                a, b = self.coordinates[first], self.coordinates[second]
                if area.covers_segment(a, b):
                    self._add(f'__floor_{ident}_{i}_{second}', first, second, math.dist(a, b),
                              'floor:'+ident, [a, b])

    def floor_start(self, raw, current_xy, *, goal_id):
        if goal_id != self.goal or current_xy is None:
            return None
        try:
            point = tuple(map(float, current_xy))
        except (TypeError, ValueError):
            return None
        if len(point) != 2:
            return None
        for ident, (area, candidates) in self.confirmed_areas.items():
            if not candidates or not area.contains(point):
                continue
            choices = []
            for node in candidates:
                position = self.coordinates[node]
                if node not in self.costs or not area.covers_segment(point, position):
                    continue
                distance = math.dist(point, position)
                choices.append((self.costs[node]+distance, node, distance, 'floor:'+ident,
                                [list(point), position], '__floor_start:'+node))
            if choices:
                projection = dict(xy=list(point), floor_area_id=ident, channel_id=None,
                                  raw_edge_id=None, raw_node_id=None, user_confirmed_alias=False)
                return self._finish_plan(dict(raw, goal_node_id=goal_id), current_xy, None, projection, min(choices))
        return None

    def interior_bend(self, point, previous, following):
        """A change in heading within one open floor area is not a junction."""
        for area, candidates in self.confirmed_areas.values():
            if not candidates or not area.contains(point):
                continue
            probes = []
            for sample in (previous, following):
                distance = math.dist(sample, point)
                if distance <= 1e-12:
                    break
                fraction = min(1., self.cell/distance)
                probes.append([a+fraction*(b-a) for a,b in zip(point, sample)])
            if len(probes) == 2 and all(area.contains(p) for p in probes):
                return True
        return False

    def _chain(self, ids):
        if not ids or len(set(ids)) != len(ids):
            raise ValueError('Reviewed chain requires unique ordered observed edge IDs.')
        path = []
        for ident in ids:
            edge = self.raw_edges.get(ident)
            if edge is None or edge['kind'] != 'observed':
                raise ValueError('Reviewed road may contain only existing observed edges.')
            if path and path[-1] != edge['source']:
                raise ValueError('Reviewed road cannot bridge missing observations.')
            if not path:
                path.append(edge['source'])
            path.append(edge['target'])
        visits = {(self.nodes[n].get('source_id'), self.nodes[n].get('walk_id')) for n in path}
        if len(visits) != 1:
            raise ValueError('A reviewed chain must stay inside one continuous recorded visit.')
        return path

    def _add(self, ident, source, target, cost, kind, points):
        self.edges[ident] = dict(id=ident, source=source, target=target, cost=float(cost),
                                kind=kind, path_relative_xy=points)
        self.adjacency[source].append((target, float(cost), ident))
        self.adjacency[target].append((source, float(cost), ident))

    def station(self, y):
        if y < self.ys[0]-1e-9 or y > self.ys[-1]+1e-9:
            raise ValueError('Reviewed correspondence may not extrapolate beyond the canonical interval.')
        i = max(0, min(len(self.ys)-2, bisect_right(self.ys, y)-1))
        fraction = max(0., min(1., (y-self.ys[i])/(self.ys[i+1]-self.ys[i])))
        return self.arc[i]+fraction*(self.arc[i+1]-self.arc[i])

    def point(self, station):
        i = max(0, min(len(self.arc)-2, bisect_right(self.arc, station)-1))
        fraction = (station-self.arc[i])/(self.arc[i+1]-self.arc[i])
        return [self.points[i][j]+fraction*(self.points[i+1][j]-self.points[i][j]) for j in (0, 1)]

    def _axis_chain(self, ids, axis):
        if type(axis) is not int or axis not in (0, 1):
            raise ValueError('A passage axis must be X or Y.')
        nodes = self._chain(ids)
        points = [self.nodes[ident]['xy'] for ident in nodes]
        rows = [(a[axis], b[axis], a[1-axis], b[1-axis], ident, False)
                for a, b, ident in zip(points, points[1:], ids)]
        if rows[-1][1] < rows[0][0]:
            rows.reverse()
            rows = [(b, a, d, c, ident, True) for a, b, c, d, ident, _ in rows]
        if any(a >= b for a, b, *_ in rows):
            raise ValueError('A passage boundary cannot double back or stop on its station axis.')
        return rows

    def _at_axis(self, rows, value):
        lo, hi, a, b, edge_id, reverse = next(row for row in rows if row[0]-1e-10 <= value <= row[1]+1e-10)
        f = max(0., min(1., (value-lo)/(hi-lo)))
        return edge_id, 1-f if reverse else f, a+f*(b-a)

    def _merge_passage(self, approach):
        axis, lower, upper, center, boundary = approach
        center_ids = {row[4] for row in center}
        if center_ids.intersection(self.edge_groups) or center_ids.intersection(self.merged_projections):
            raise ValueError('Merged passage representatives need independent observed edges.')
        by_edge = {ident: {} for ident in center_ids}
        aliases = set()
        for ident, edge in self.raw_edges.items():
            if edge['kind'] != 'observed' or ident in self.edge_groups or ident in self.merged_projections or ident in center_ids:
                continue
            a, b = edge['path_relative_xy']
            u, v = a[axis], b[axis]
            if not (lower <= min(u,v) < max(u,v) <= upper):
                continue
            cu, cv = (self._at_axis(center, s)[2] for s in (u,v))
            across = b[1-axis]-a[1-axis]
            advance = v-u
            cosine = (advance*advance+across*(cv-cu))/(math.hypot(advance,across)*math.hypot(advance,cv-cu))
            if cosine < math.cos(math.radians(36)):
                continue
            if any(not min(c,self._at_axis(boundary,s)[2])-self.snap <= p[1-axis] <= max(c,self._at_axis(boundary,s)[2])+self.snap
                   for s,c,p in ((u,cu,a),(v,cv,b))):
                continue
            self.merged_visits[ident] = self._at_axis(center,(u+v)*.5)[0]
            self.merged_projections[ident] = (axis,center)
            for node, point in ((edge['source'],a),(edge['target'],b)):
                target, fraction, side = self._at_axis(center,point[axis])
                links = by_edge[target]
                station = round(fraction,10)
                proj = links.get(station)
                if proj is None:
                    proj = '__passage_station_'+target+'_'+str(len(links))
                    xy = list(point)
                    xy[1-axis] = side
                    links[station] = proj
                    self.coordinates[proj] = xy
                    self.adjacency[proj] = []
                aliases.add((node,proj))
        token = f'passage:{axis}:{center[0][4]}'
        display_points = []
        for lo, _, side, _, _, _ in center:
            display_points.append([lo,side] if axis==0 else [side,lo])
        _, hi, _, side, _, _ = center[-1]
        display_points.append([hi,side] if axis==0 else [side,hi])
        indices = guidance_course_indices(display_points,self.cell)
        self.merged_display_paths.append(dict(id=token, edge_ids=[row[4] for row in center],
                                              path_relative_xy=[display_points[i] for i in indices]))
        for ident, stations in sorted(by_edge.items()):
            edge = self.raw_edges[ident]
            start,end = edge['source'],edge['target']
            for f, node in ((0.,start),(1.,end)):
                original = stations.get(f)
                if original is not None and original != node:
                    aliases.add((original,node))
                stations[f] = node
            cuts = sorted(stations.items())
            self.merged_road_edges[ident] = cuts
            self.merged_projections[ident] = (axis,center)
            for i,((_,a),(_,b)) in enumerate(zip(cuts,cuts[1:])):
                first,last = self.coordinates[a],self.coordinates[b]
                self._add(ident+'-passage-'+str(i),a,b,math.dist(first,last),
                          token,[first,last])
        for i,(node,projected) in enumerate(sorted(aliases)):
            if node != projected:
                self._add('__passage_alias_'+str(len(self.edges))+'_'+str(i),node,projected,0.,'passage_alias',[])

    def passage_projection(self, point, snap_limit):
        """Map a point between two reviewed visits to their shared passage."""
        x, y = point
        for ident in self.passage_match_edges:
            first, last = self.raw_edges[ident]['path_relative_xy']
            if not min(first[1], last[1]) <= y <= max(first[1], last[1]):
                continue
            fraction = (y-first[1])/(last[1]-first[1])
            alias_x = first[0]+fraction*(last[0]-first[0])
            canonical_x = self.point(self.station(y))[0]
            left, right = sorted((alias_x, canonical_x))
            if left-snap_limit <= x <= right+snap_limit:
                return abs(x-alias_x), ident, fraction, [alias_x, y]
        for axis, lower, upper, center, boundary in self.approaches:
            station, side = point[axis], point[1-axis]
            if lower <= station <= upper:
                edge, f, center_side = self._at_axis(center, station)
                other_side = self._at_axis(boundary, station)[2]
                left, right = sorted((center_side, other_side))
                if left-snap_limit <= side <= right+snap_limit:
                    xy = list(point)
                    xy[1-axis] = center_side
                    return abs(side-center_side), edge, f, xy
        return None

    def _station_index(self, station):
        i = bisect_left(self.stations, station)
        if i and (i == len(self.stations) or abs(self.stations[i-1]-station) < abs(self.stations[i]-station)):
            i -= 1
        return i

    def supports_tie(self, options, previous=None, budget=None):
        if not options or any(item[1] not in self.edge_groups for item in options):
            return False
        stations = [self.station(item[3][1]) for item in options]
        if max(stations)-min(stations) > 2*self.snap+1e-9:
            return False
        if previous is not None:
            if not isinstance(previous, dict) or previous.get('edge_id') not in self.edge_groups:
                return False
            prior = self.station(previous['xy'][1])
            if any(abs(s-prior) > budget+1e-9 for s in stations):
                return False
        return True

    def display_geometry(self, geometry):
        """Preserve unsuppressed raw fragments and show one reviewed outer road."""
        approach_aliases = dict(self.merged_visits)
        for _, lower, upper, center, boundary in self.approaches:
            for a, b, _, _, edge_id, _ in boundary:
                if lower <= a and b <= upper:
                    approach_aliases[edge_id] = self._at_axis(center, (a+b)*.5)[0]
        hidden = set(self.edge_groups) | set(approach_aliases) | set(self.merged_road_edges)
        channels = []
        # Rebuild only affected display fragments. Unreviewed roads keep their
        # existing anchored representation and all real branch attachments.
        for channel in geometry['channels']:
            if not hidden.intersection(channel['edge_ids']):
                channels.append(dict(channel)); continue
            for ident in channel['edge_ids']:
                if ident not in hidden:
                    edge = self.raw_edges[ident]
                    channels.append(dict(id='raw:'+ident, edge_ids=[ident],
                                         path_relative_xy=[list(p) for p in edge['path_relative_xy']]))
        indices = guidance_course_indices(self.points, self.cell)
        channels.append(dict(id='reviewed:'+self.id, edge_ids=list(self.canonical_ids),
                             path_relative_xy=[self.points[i] for i in indices]))
        channels.extend(self.merged_display_paths)
        representatives = dict(geometry.get('hidden_edge_representatives', {}))
        representatives.update(approach_aliases)
        representatives.update((ident, self.canonical_ids[0]) for ident in self.alias_ids)
        representatives.update((e['id'], self.canonical_ids[0]) for e in self.raw_edges.values()
                               if e['kind'] == 'junction' and e['source'] in self.node_station
                               and e['target'] in self.node_station)
        areas = [dict(id=ident, polygon_xy=area.points) for ident, (area, _) in self.confirmed_areas.items()]
        return dict(geometry, channels=channels, hidden_edge_representatives=representatives,
                    reviewed_channel_id=self.id, identity_source='user_explicit_same_passage',
                    confirmed_areas=areas, arrival_area=self.arrival_area.points if self.arrival_area is not None else None)

    def plan(self, raw, current_xy=None):
        start = raw.get('start_projection')
        if start is None or raw.get('goal_node_id') != self.goal:
            return raw
        ident = start.get('edge_id'); node = start.get('node_id')
        station = None
        if ident in self.edge_groups:
            station = self.station(start['xy'][1])
        elif ident is None and node in self.node_station:
            station = self.node_station[node]
        projection = dict(xy=list(start['xy']), raw_edge_id=ident, raw_node_id=node,
                          channel_id=self.id if station is not None else None,
                          user_confirmed_alias=station is not None and ident not in self.canonical_ids)
        choices = []
        if station is not None:
            projection.update(xy=self.point(station), station=station)
            i = bisect_left(self.stations, station)
            for j in sorted({max(0, i-1), min(len(self.stations)-1, i)}):
                endpoint = self.station_nodes[j]; partial = abs(self.stations[j]-station)
                choices.append((partial+self.costs.get(endpoint, math.inf), endpoint, partial,
                                'canonical', [projection['xy'], self.coordinates[endpoint]], '__reviewed_start'))
        elif ident is not None:
            terminal = self.merged_projections.get(ident)
            partial_kind = 'observed'
            if terminal is not None:
                axis,center = terminal
                partial_kind = f'passage:{axis}:{center[0][4]}'
                representative, fraction, side = self._at_axis(center, start['xy'][axis])
                projection['xy'][1-axis] = side
                cuts = self.merged_road_edges[representative]
                i = bisect_left(cuts,(fraction,''))
                options = [cuts[j][1] for j in sorted({max(0,i-1),min(len(cuts)-1,i)})]
                termini = [(endpoint, math.dist(projection['xy'],self.coordinates[endpoint])) for endpoint in options]
                ident = representative
            else:
                edge = self.raw_edges[ident]; fraction = start['edge_fraction']
                termini = [(edge['source'], fraction*edge['cost']), (edge['target'], (1-fraction)*edge['cost'])]
            for endpoint, partial in termini:
                choices.append((partial+self.costs.get(endpoint, math.inf), endpoint, partial,
                                partial_kind, [projection['xy'], self.coordinates[endpoint]], ident))
        else:
            choices.append((self.costs.get(node, math.inf), node, 0., 'observed', [projection['xy']], ''))
        return self._finish_plan(raw, current_xy, station, projection, min(choices))

    def _finish_plan(self, raw, current_xy, station, projection, choice):
        cost, endpoint, partial, kind, prefix, prefix_id = choice
        common = dict(raw, raw_reachable=raw['reachable'], raw_reason=raw['reason'], raw_cost=raw.get('cost'),
                      navigation_projection=projection, reviewed_channel_id=self.id)
        if not math.isfinite(cost):
            return dict(common, reachable=False, reason='disconnected', cost=None,
                        navigation_path_segments_relative_xy=[], controller_xy=None)
        legs = []
        if partial > 1e-10:
            legs.append((kind, prefix, prefix_id))
        while endpoint not in self.goal_nodes:
            target, edge_id = self.onward[endpoint]; edge = self.edges[edge_id]
            points = edge['path_relative_xy']
            if endpoint != edge['source']:
                points = list(reversed(points))
            legs.append((edge['kind'], points, edge_id)); endpoint = target
        segments, current, tokens, transitions = [], [], [], []
        frame = 'canonical' if station is not None else 'raw'
        first_frame = None
        first_transition_kind = None
        def flush():
            if len(current) >= 2:
                segments.append(list(current))
            current.clear()
        for kind, points, edge_id in legs:
            if kind in ('reviewed_alias','passage_alias'):
                if not segments and len(current) >= 2:
                    first_transition_kind = kind
                flush(); transitions.append(edge_id)
                if kind == 'reviewed_alias':
                    frame = 'raw' if frame == 'canonical' else 'canonical'
                tokens.append(edge_id); continue
            if len(points) < 2 or math.dist(points[0], points[-1]) <= 1e-10:
                continue
            if first_frame is None:
                first_frame = frame
            token = ('channel:'+self.id+('+' if points[-1][1] > points[0][1] else '-')
                     if kind == 'canonical' else edge_id)
            if kind.startswith('passage:'):
                axis = int(kind.split(':')[1])
                token = kind + ('+' if points[-1][axis] > points[0][axis] else '-')
            if not tokens or tokens[-1] != token:
                tokens.append(token)
            if not current:
                current.append(list(points[0]))
            for point in points[1:]:
                if math.dist(current[-1], point) > 1e-10:
                    current.append(list(point))
        flush()
        display = [[path[i] for i in guidance_course_indices(path, self.cell)] for path in segments]
        guidance = segments[0] if segments else []
        # If zero-cost identity precedes the first actual leg, its represented
        # start belongs to that leg's frame. This remains an internal control
        # coordinate and is never written back into measured localization.
        controller = (list(guidance[0]) if guidance and math.dist(guidance[0], projection['xy']) > 1e-8
                      else list(projection['xy']))
        if station is None and current_xy is not None and first_frame != 'canonical':
            controller = list(map(float, current_xy))
        return dict(common, reachable=True, reason='arrived' if cost <= 1e-10 else 'ok', cost=cost,
                    goal_entrance_node_id=endpoint,
                    navigation_path_segments_relative_xy=display, guidance_segments_relative_xy=segments,
                    guidance_path_relative_xy=guidance,
                    guidance_display_path_indices=guidance_course_indices(guidance, self.cell),
                    navigation_route_tokens=tokens, guidance_frame_id=first_frame or frame,
                    semantic_alias_transitions=transitions, first_transition_kind=first_transition_kind,
                    first_passage_transition=first_transition_kind == 'passage_alias',
                    controller_xy=controller)
