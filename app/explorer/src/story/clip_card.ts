// One clip in the scene: a card that shows a picture of the video, with the pitch lines and the ball marked on it.
import { CanvasTexture, DoubleSide, LinearFilter, LinearMipmapLinearFilter, Mesh, MeshBasicMaterial, PlaneGeometry, SRGBColorSpace } from 'three';
import { projectIn } from '../geometry.js';
import { PICTURE_HEIGHT, PICTURE_WIDTH } from '../show/camera_math.js';
import { drawingOn } from '../show/page_parts.js';
import { PITCH } from '../show/pitch.js';
import type { Camera, Pixel, Place } from '../show/space.js';
import type { BallSighting } from './ball_sightings.js';
import { COLOURS } from './colours.js';
import type { Area } from './contact_views.js';
import { WHOLE_PICTURE } from './contact_views.js';
import { mixNumbers } from './motion_math.js';
import type { CardPose } from './motion_math.js';

const HD: readonly [number, number] = [PICTURE_WIDTH, PICTURE_HEIGHT];
const FARTHEST_LINE = 53; // metres from the goal line: only this half is drawn
const HALF_PITCH: readonly (readonly Place[])[] = [...PITCH.lines.map((path) => path.filter(([along]) => along < FARTHEST_LINE)).filter((path) => path.length > 1), ...PITCH.goalFrame];

// A flat canvas standing in the scene.
export class Panel {
  readonly mesh: Mesh<PlaneGeometry, MeshBasicMaterial>;
  readonly canvas = document.createElement('canvas');
  protected readonly drawing: CanvasRenderingContext2D;
  private readonly texture: CanvasTexture;
  private drawnAs = '';
  constructor(width: number, height: number) {
    this.canvas.width = width;
    this.canvas.height = height;
    this.drawing = drawingOn(this.canvas);
    this.drawing.lineCap = this.drawing.lineJoin = 'round';
    this.texture = new CanvasTexture(this.canvas);
    this.texture.colorSpace = SRGBColorSpace;
    // smaller copies for the graphics card: without them a picture shimmers while its card shrinks or flies
    this.texture.generateMipmaps = true;
    this.texture.minFilter = LinearMipmapLinearFilter;
    this.texture.magFilter = LinearFilter;
    this.texture.anisotropy = 4;
    this.mesh = new Mesh(new PlaneGeometry(1, 1), new MeshBasicMaterial({ map: this.texture, transparent: true, side: DoubleSide }));
    this.mesh.visible = false;
  }
  place({ centre, turn, width, height, opacity }: CardPose): void {
    this.mesh.visible = opacity > 0.01;
    this.mesh.position.copy(centre);
    this.mesh.quaternion.copy(turn);
    this.mesh.scale.set(width, height, 1);
    this.mesh.material.opacity = opacity;
    this.mesh.material.depthWrite = opacity > 0.9;
  }
  dispose(): void { this.texture.dispose(); this.mesh.geometry.dispose(); this.mesh.material.dispose(); }
  // Draws anew only where something changed: `name` says what is on the card.
  protected redraw(name: string, draw: () => void): void {
    if (name === this.drawnAs || !this.mesh.visible) return;
    this.drawnAs = name;
    draw();
    this.texture.needsUpdate = true;
  }
  protected drawEdge(colour: string, width: number): void {
    this.drawing.strokeStyle = colour;
    this.drawing.lineWidth = 2 * width; // the outer half is off the canvas
    this.drawing.strokeRect(0, 0, this.canvas.width, this.canvas.height);
  }
}

export interface CardContent {
  readonly picture: ImageBitmap | null;
  readonly pictureName: string;
  readonly stretch: string; // pictures of one stretch follow on each other; at a change of stretch the card cross-fades
  readonly lines: Camera | null; // the camera to draw the pitch lines with
  readonly linesShare: number; // they draw themselves
  readonly ball: BallSighting | null;
  readonly pulse: number; // 0 to 1: how far the mark on the ball has closed in
  readonly isLit: boolean; // at the moment of contact
  readonly closeUp?: { readonly area: Area; readonly picture: ImageBitmap | null; readonly share: number } | null; // the part it goes into, and how far
  readonly foot?: { readonly area: Area; readonly picture: ImageBitmap; readonly isLeft: boolean } | null; // small, in a corner
}
const FOOT_SHARE = 0.62; // of the card's height
const areaBetween = (from: Area, to: Area, share: number): Area => ({
  left: mixNumbers(from.left, to.left, share), top: mixNumbers(from.top, to.top, share), width: mixNumbers(from.width, to.width, share), height: mixNumbers(from.height, to.height, share),
});
const PULSE_STEPS = 14;
const FADE = 0.3; // seconds
export class ClipCard extends Panel {
  private readonly before = document.createElement('canvas'); // what the card showed when the stretch changed
  private stretch = '';
  private faded = FADE; // seconds since then
  constructor() { super(640, 360); this.before.width = 640; this.before.height = 360; }
  // `isItsTurn`: a new picture may be drawn now; else it waits for the next time.
  show(content: CardContent, seconds: number, isItsTurn = true): void {
    const { picture, pictureName, stretch, lines, linesShare, ball, pulse, isLit, closeUp, foot } = content;
    this.faded += seconds;
    if (stretch !== this.stretch) {
      if (this.stretch) { drawingOn(this.before).drawImage(this.canvas, 0, 0); this.faded = 0; }
      this.stretch = stretch;
    }
    if (!isItsTurn) return;
    const fade = Math.min(1, this.faded / FADE);
    const pulseStep = Math.round(pulse * PULSE_STEPS);
    const closeUpStep = closeUp ? Math.round(closeUp.share * 200) : 0;
    const name = [
      picture ? pictureName : 'empty', stretch, fade.toFixed(2), lines ? Math.round(linesShare * 30) : '', ball ? pulseStep : '', isLit, closeUpStep, closeUp?.picture ? 'sharp' : '', foot ? 'foot' : '',
    ].join();
    this.redraw(name, () => {
      const { width, height } = this.canvas;
      this.drawing.fillStyle = '#232a35';
      this.drawing.fillRect(0, 0, width, height);
      this.area = closeUp ? areaBetween(WHOLE_PICTURE, closeUp.area, closeUpStep / 200) : WHOLE_PICTURE;
      if (picture) this.drawPart(picture, WHOLE_PICTURE, 1);
      if (closeUp?.picture) this.drawPart(closeUp.picture, closeUp.area, Math.min(1, closeUpStep / 80)); // the sharper picture comes up during the first part of the way
      if (lines) this.drawPitchLines(lines, linesShare);
      if (ball) this.markBall(ball, pulseStep / PULSE_STEPS);
      if (foot) this.drawFoot(foot, ball, pulseStep / PULSE_STEPS, isLit);
      this.drawEdge(isLit ? COLOURS.mark : COLOURS.ink, isLit ? 11 : 4);
      if (fade < 1) {
        this.drawing.globalAlpha = 1 - fade;
        this.drawing.drawImage(this.before, 0, 0);
        this.drawing.globalAlpha = 1;
      }
    });
  }
  private area: Area = WHOLE_PICTURE; // the part of the picture that fills the card
  private toCanvas([across, down]: Pixel): Pixel { return [(across - this.area.left) * this.canvas.width / this.area.width, (down - this.area.top) * this.canvas.height / this.area.height]; }
  // Draws a picture of some part of the video's picture where that part is on the card.
  private drawPart(picture: ImageBitmap, { left, top, width, height }: Area, opacity: number): void {
    const [across, down] = this.toCanvas([left, top]);
    this.drawing.globalAlpha = opacity;
    this.drawing.drawImage(picture, across, down, width * this.canvas.width / this.area.width, height * this.canvas.height / this.area.height);
    this.drawing.globalAlpha = 1;
  }
  private drawFoot({ area, picture, isLeft }: NonNullable<CardContent['foot']>, ball: BallSighting | null, pulse: number, isLit: boolean): void {
    const side = this.canvas.height * FOOT_SHARE;
    const [left, top] = [isLeft ? 0 : this.canvas.width - side, this.canvas.height - side];
    this.drawing.save();
    this.drawing.beginPath();
    this.drawing.rect(left, top, side, side);
    this.drawing.clip();
    this.drawing.drawImage(picture, left, top, side, side);
    if (ball) this.drawRing([left + (ball.centre[0] - area.left) * side / area.width, top + (ball.centre[1] - area.top) * side / area.height], ball.radius * side / area.width, pulse);
    this.drawing.restore();
    this.drawing.strokeStyle = isLit ? COLOURS.mark : COLOURS.ink;
    this.drawing.lineWidth = isLit ? 9 : 5;
    this.drawing.strokeRect(left, top, side, side);
  }
  private drawPitchLines(camera: Camera, share: number): void {
    const paths = HALF_PITCH.map((path) => path.slice(0, Math.max(2, Math.ceil(path.length * share))).map((place) => projectIn(camera, place, HD)));
    for (const [colour, width] of [[`${COLOURS.ink}b0`, 10], [COLOURS.foundLine, 6]] as const) {
      this.drawing.beginPath();
      for (const path of paths) {
        let isDown = false;
        for (const point of path) {
          if (point) { const [across, down] = this.toCanvas(point); if (isDown) this.drawing.lineTo(across, down); else this.drawing.moveTo(across, down); }
          isDown = point !== null;
        }
      }
      this.drawing.strokeStyle = colour;
      this.drawing.lineWidth = width;
      this.drawing.stroke();
    }
  }
  // Draws a ring that closes in on the ball.
  private markBall({ centre, radius }: BallSighting, pulse: number): void {
    this.drawRing(this.toCanvas(centre), radius * this.canvas.width / this.area.width, pulse);
  }
  private drawRing([across, down]: Pixel, radius: number, pulse: number): void {
    const size = Math.max(18, radius * 1.5) + 70 * (1 - pulse);
    for (const [colour, width] of [[`${COLOURS.ink}d0`, 15], [COLOURS.mark, 9]] as const) {
      this.drawing.beginPath();
      this.drawing.arc(across, down, size, 0, 7);
      this.drawing.strokeStyle = colour;
      this.drawing.lineWidth = width;
      this.drawing.stroke();
    }
  }
}
