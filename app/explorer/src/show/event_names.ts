// Which names the chart writes over its events, and where. One rule for every scene: each event has its
// line and is named. Those too close for names of their own share one ("Goal line, post, net").
import type { LabelBox } from './label_places.js';
import type { SceneEvent } from './scene_model.js';

// after another event under the same name
const SHORT_NAMES: Readonly<Partial<Record<string, string>>> = { 'goal line': 'line' };

// One or more events under one name, and the box it goes in.
export interface NamedGroup {
  readonly events: readonly SceneEvent[]; // in order of time
  readonly name: string;
  readonly box: LabelBox;
}

// The row the names are written in. All lengths in pixels.
export interface NameRow {
  readonly width: number;
  readonly height: number;
  readonly closest: number; // events nearer to one another than this always share a name
  readonly placeOf: (time: number) => number;
  readonly widthOf: (name: string) => number; // of a name with the room beside it
}

interface Group {
  readonly events: readonly SceneEvent[];
  readonly name: string;
  readonly place: number; // of the first one's line
  readonly width: number;
}

// Returns the events of a scene with their names, from left to right. Where names would touch, the two
// groups nearest to one another become one, until none does.
export function nameEvents(events: readonly SceneEvent[], row: NameRow): NamedGroup[] {
  const inOrder = [...events].sort((first, second) => first.time - second.time);
  let groups = closeOnes(inOrder, row).map((group) => groupOf(group, row));
  let sides = bestSides(groups, row);
  while (sides.touching && groups.length > 1) {
    groups = withNearestJoined(groups, row);
    sides = bestSides(groups, row);
  }
  return groups.map(({ events: named, name }, index) => ({ events: named, name, box: sides.boxes[index] }));
}

// Returns the events in groups of those too close to one another for a line and a name each.
function closeOnes(events: readonly SceneEvent[], { placeOf, closest }: NameRow): SceneEvent[][] {
  const groups: SceneEvent[][] = [];
  for (const event of events) {
    const last = groups.at(-1);
    if (last && placeOf(event.time) - placeOf(last[0].time) < closest) last.push(event);
    else groups.push([event]);
  }
  return groups;
}

function groupOf(events: readonly SceneEvent[], { placeOf, widthOf }: NameRow): Group {
  const name = events
    .map((event, index) => (index ? SHORT_NAMES[event.name] ?? event.name : event.name)).join(', ');
  return { events, name, place: placeOf(events[0].time), width: widthOf(name) };
}

function withNearestJoined(groups: readonly Group[], row: NameRow): Group[] {
  const gaps = groups.slice(1).map((group, index) => group.place - groups[index].place);
  const nearest = gaps.indexOf(Math.min(...gaps));
  const joined = groupOf([...groups[nearest].events, ...groups[nearest + 1].events], row);
  return [...groups.slice(0, nearest), joined, ...groups.slice(nearest + 2)];
}

// Returns the best boxes for the names, and how many of them touch another name, cover its line or leave
// the row. A name is to the right of its line, or to the left where that is taken.
function bestSides(
  groups: readonly Group[], { width, height }: NameRow,
): { readonly boxes: readonly LabelBox[]; readonly touching: number } {
  const boxOf = (group: Group, isLeft: boolean): LabelBox => ({
    left: isLeft ? group.place - group.width : group.place,
    right: isLeft ? group.place : group.place + group.width,
    top: 0, bottom: height,
  });
  let best = { cost: Infinity, boxes: [] as readonly LabelBox[], touching: 0 };
  for (let way = 0; way < 2 ** groups.length; way += 1) {
    const boxes = groups.map((group, index) => boxOf(group, Boolean(way & (1 << index))));
    const moved = boxes.filter((box, index) => box.left < groups[index].place).length;
    const touching = boxes.filter((box, index) => box.left < 0 || box.right > width
      || (index && box.left < boxes[index - 1].right)
      || groups.some(({ place }) => place > box.left && place < box.right)).length;
    const cost = touching * groups.length * 2 + moved;
    if (cost < best.cost) best = { cost, boxes, touching };
  }
  return best;
}
