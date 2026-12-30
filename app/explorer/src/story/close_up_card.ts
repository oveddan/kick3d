// The kicker enlarged out of one picture, with the joints found in it.
import { skeleton } from '../geometry.js';
import { COCO_BONES, FACE_JOINTS } from '../live/run_model.js';
import type { Pixel } from '../show/space.js';
import { COLOURS } from './colours.js';
import { Panel } from './clip_card.js';
import type { Crop } from './layouts.js';

const SIDE = 448;
export class CloseUpCard extends Panel {
  constructor() { super(SIDE, SIDE); }
  // Shows as many of the joints as have come, from the hips outwards; a view that the 3D left out has grey ones.
  show(picture: ImageBitmap | null, joints: readonly (Pixel | null)[], crop: Crop, share: number, isUsed: boolean): void {
    const step = Math.round(share * ARRIVAL.length);
    this.redraw(`${picture ? 'picture' : 'empty'} ${step}`, () => {
      this.drawing.fillStyle = '#232a35';
      this.drawing.fillRect(0, 0, SIDE, SIDE);
      if (picture) this.drawing.drawImage(picture, 0, 0, SIDE, SIDE);
      const shown = new Set(ARRIVAL.slice(0, step));
      const onCard = joints.map((joint, index): Pixel | null => (
        joint && index >= FACE_JOINTS && shown.has(index) ? [(joint[0] + 0.5 - crop.left) * SIDE / crop.side, (joint[1] + 0.5 - crop.top) * SIDE / crop.side] : null
      ));
      skeleton(this.drawing, onCard, COCO_BONES, isUsed ? COLOURS.joints : COLOURS.leftOut, 10);
      this.drawEdge(COLOURS.ink, 4);
    });
  }
}
const ARRIVAL = [11, 12, 13, 14, 15, 16, 17, 18, 5, 6, 7, 8, 9, 10]; // the order the joints come in
