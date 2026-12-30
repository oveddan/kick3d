// Lines of a width in pixels: thin ones are lost in a video call.
import { Quaternion, Vector3 } from 'three';
import type { Object3D } from 'three';
import { LineMaterial } from 'three/examples/jsm/lines/LineMaterial.js';
import { LineSegments2 } from 'three/examples/jsm/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/examples/jsm/lines/LineSegmentsGeometry.js';
import type { Place } from '../show/space.js';

export interface LineLook { readonly colour: string; readonly width: number; readonly opacity?: number; readonly isDashed?: boolean; readonly dash?: number }
const materialOf = ({ colour, width, opacity = 1, isDashed = false, dash = 0.25 }: LineLook) => new LineMaterial({
  color: colour, linewidth: width, transparent: true, opacity, dashed: isDashed, dashSize: dash, gapSize: dash, depthWrite: false,
});

// Several paths as one object.
export class ThickLines extends LineSegments2 {
  constructor(paths: readonly (readonly Place[])[], look: LineLook) {
    super(new LineSegmentsGeometry(), materialOf(look));
    this.frustumCulled = false;
    this.showPaths(paths);
  }
  showPaths(paths: readonly (readonly Place[])[]): void {
    const ends = paths.flatMap((path) => path.slice(1).flatMap((place, index) => [...(path[index] ?? place), ...place]));
    this.visible = ends.length > 0;
    if (!ends.length) return;
    this.geometry.dispose();
    this.geometry = new LineSegmentsGeometry();
    this.geometry.setPositions(ends);
    if (this.material.dashed) this.computeLineDistances();
  }
  setOpacity(opacity: number): void {
    this.material.opacity = opacity;
    this.visible = opacity > 0.01;
  }
}

const ALONG = new Vector3(0, 0, 1);
// One straight line that can grow: its far end moves without a new geometry.
export class GrowingLine extends LineSegments2 {
  constructor(look: LineLook) {
    super(new LineSegmentsGeometry(), materialOf(look));
    this.geometry.setPositions([0, 0, 0, 0, 0, 1]);
    this.frustumCulled = false;
  }
  show(from: Vector3, to: Vector3, share: number, opacity: number): void {
    const way = to.clone().sub(from);
    const length = way.length() * share;
    this.visible = opacity > 0.01 && length > 1e-4;
    if (!this.visible) return;
    this.position.copy(from);
    this.quaternion.copy(new Quaternion().setFromUnitVectors(ALONG, way.normalize()));
    this.scale.set(1, 1, length);
    this.material.opacity = opacity;
  }
}

// Lets go of what the lines in a part of the scene hold on the graphics card. The other shapes are shared.
export function disposeLines(part: Object3D): void {
  part.traverse((object) => { if (object instanceof LineSegments2) { object.geometry.dispose(); object.material.dispose(); } });
}
