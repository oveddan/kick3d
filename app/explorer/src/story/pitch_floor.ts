// The ground: grass with the lines of the pitch and the goal, and a faint grid of five metres as a scale.
import { Color, Group, Mesh, MeshBasicMaterial, PlaneGeometry, RingGeometry } from 'three';
import { BufferAttribute } from 'three';
import type { Vector3 } from 'three';
import { PITCH } from '../show/pitch.js';
import type { Place } from '../show/space.js';
import { COLOURS } from './colours.js';
import { vectorOf } from './motion_math.js';
import { ThickLines } from './thick_lines.js';

const PAPER = new Color(COLOURS.background);
const SQUARE = 5; // metres: a side of the grid
const [GRID_LENGTH, GRID_SIDE] = [105, 30];
const FAR_AWAY = { from: 20, to: 420, middle: 45 }; // metres: beyond the pitch the grass goes over into the paper

function gridLines(): Place[][] {
  const lines: Place[][] = [];
  for (let along = SQUARE; along < GRID_LENGTH; along += SQUARE) lines.push([[along, -GRID_SIDE, -0.01], [along, GRID_SIDE, -0.01]]);
  for (let across = -GRID_SIDE; across <= GRID_SIDE; across += SQUARE) lines.push([[0, across, -0.01], [GRID_LENGTH, across, -0.01]]);
  return lines;
}
// Returns a wide ring whose colour goes from that of grass to that of the paper.
function farGround(): Mesh<RingGeometry, MeshBasicMaterial> {
  const ring = new RingGeometry(FAR_AWAY.from, FAR_AWAY.to, 48, 6);
  const [places, near] = [ring.getAttribute('position'), new Color(COLOURS.farGrass)];
  const colours = new Float32Array(places.count * 3);
  for (let index = 0; index < places.count; index++) {
    const off = Math.hypot(places.getX(index), places.getY(index));
    near.clone().lerp(PAPER, Math.min(1, (off - FAR_AWAY.from) / (FAR_AWAY.to - FAR_AWAY.from) * 1.25)).toArray(colours, index * 3);
  }
  ring.setAttribute('color', new BufferAttribute(colours, 3));
  const ground = new Mesh(ring, new MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false }));
  ground.position.set(FAR_AWAY.middle, 0, -0.3);
  ground.renderOrder = -2;
  return ground;
}

export class PitchFloor extends Group {
  private readonly far = farGround();
  private readonly grid = new ThickLines(gridLines(), { colour: COLOURS.grassGrid, width: 1.6 });
  private readonly painted = new ThickLines(PITCH.lines, { colour: COLOURS.pitchLine, width: 3 });
  private readonly goal = new ThickLines(PITCH.goalFrame, { colour: '#ffffff', width: 5 });
  private readonly net = new ThickLines(PITCH.net, { colour: COLOURS.pitchLine, width: 1.5 });
  private readonly colours: readonly { readonly material: { readonly color: Color }; readonly full: Color }[];
  constructor() {
    super();
    const { start, end, side } = PITCH.grass;
    const grass = new Mesh(new PlaneGeometry(end - start, 2 * side), new MeshBasicMaterial({ color: COLOURS.grass }));
    grass.position.set((start + end) / 2, 0, -0.04);
    this.colours = [
      { material: grass.material, full: new Color(COLOURS.grass) }, { material: this.grid.material, full: new Color(COLOURS.grassGrid) },
      { material: this.painted.material, full: new Color(COLOURS.pitchLine) },
      { material: this.goal.material, full: new Color('#ffffff') }, { material: this.net.material, full: new Color('#c9d2bd') },
    ];
    this.add(this.far, grass, this.grid, this.painted, this.net, this.goal);
  }
  // Comes up out of the paper once the story reaches the pitch. By colour and not by opacity: where the pieces of a line
  // overlap, a transparent line shows a dot.
  setStrength(strength: number): void {
    this.visible = strength > 0.01;
    this.far.material.opacity = strength;
    for (const { material, full } of this.colours) material.color.lerpColors(PAPER, full, strength);
  }
}

// One side of a square of the grid, drawn strong: what five metres look like here.
export class ScaleBar extends Group {
  readonly labelPlace: Vector3;
  private readonly bar: ThickLines;
  constructor(kickPlace: Place) {
    super();
    const along = SQUARE * Math.max(1, Math.round(kickPlace[0] / SQUARE));
    const across = SQUARE * (Math.round(kickPlace[1] / SQUARE) + (kickPlace[1] >= 0 ? 2 : -2));
    const [from, to]: [Place, Place] = [[along, across, 0.02], [along + SQUARE, across, 0.02]];
    const tickAt = ([x, y, z]: Place): Place[] => [[x, y - 0.6, z], [x, y + 0.6, z]];
    this.bar = new ThickLines([[from, to], tickAt(from), tickAt(to)], { colour: COLOURS.ink, width: 5 });
    this.labelPlace = vectorOf([along + SQUARE / 2, across, 0]);
    this.add(this.bar);
  }
  show(strength: number): void { this.bar.setOpacity(strength); }
}
