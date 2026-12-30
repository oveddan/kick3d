// The colours and sizes of everything that is drawn on a canvas, for the two looks of the page. The
// rest of the look is in show.css: the classic one first, and the new one on top of it.
import { setting } from './settings.js';

// Plain ground round the grass.
export interface Surround {
  readonly colour: string;
  readonly metres: number;
  readonly fadeFrom: number; // metres from the camera on which it fades away
}

interface Theme {
  readonly grass: readonly string[]; // of the mown stripes, in turn
  readonly surround: Surround | null;
  readonly line: string;
  readonly linePaint: number;
  readonly shadowOpacity: number;
  readonly limbRadius: number | null;
  readonly footprint: { readonly edgeMetres: number; readonly fill: number; readonly edge: number };
  readonly ballTrack: {
    readonly lineMetres: number;
    readonly dotMetres: number;
    readonly smallestDot: number;
    readonly opacity: number;
  };
  readonly stand: { readonly font: string; readonly line: number; readonly chosenLine: number };
  readonly labels: {
    readonly weight: number;
    readonly family: string;
    readonly background: string;
    readonly corner: number; // the radius, as a share of a label's height
    readonly namesEveryone: boolean;
    readonly hasNamePlates: boolean;
    readonly avoidsPlayers: boolean;
    readonly namePlate: string | null; // its colour
    readonly isUppercase: boolean;
    readonly nameRems: number;
    readonly nameOpacity: number;
  };
  readonly otherColours: readonly string[]; // of players whose role has no colour of its own
  readonly footColour: string;
  readonly smallestBallInMove: number;
}

const CLASSIC: Theme = {
  grass: ['#1c5232', '#1f5b37'],
  surround: null,
  line: '#e6ebf2',
  linePaint: 0.75, // opacity of the painted lines
  shadowOpacity: 0.4,
  footprint: { edgeMetres: 0.14, fill: 0.1, edge: 0.9 },
  ballTrack: { lineMetres: 0.02, dotMetres: 0.03, smallestDot: 2, opacity: 0.6 },
  stand: { font: '600 24px system-ui, sans-serif', line: 2, chosenLine: 3.5 },
  labels: {
    weight: 650, family: 'system-ui, sans-serif', background: '#0c0e12d9', corner: 1 / 4,
    namesEveryone: true, hasNamePlates: false, avoidsPlayers: false, namePlate: null, isUppercase: false,
    nameRems: 0.72, nameOpacity: 0.7,
  },
  otherColours: ['#c9b6ff', '#ffb3a7', '#9fe0d6', '#d7e08a', '#b8c0cc'],
  footColour: '#fff27a', // of the kicking foot on the chart, as on the stage
  limbRadius: null, // metres; null: each limb as thick as a grown player's, shaded to look round
  smallestBallInMove: 7, // pixels of the picture: a whole move is seen from far off
};

const DISPLAY = '"Barlow Condensed", "Arial Narrow", "Roboto Condensed", Arial, sans-serif';

const NEW: Theme = {
  grass: ['#254a39', '#28503e'],
  // plain ground round the grass, instead of a black void; from `fadeFrom` metres on it fades away
  surround: { colour: '#1d3a2d', metres: 3000, fadeFrom: 130 },
  line: '#f4f2ec',
  linePaint: 0.9,
  shadowOpacity: 0.5,
  footprint: { edgeMetres: 0.05, fill: 0.07, edge: 0.75 },
  ballTrack: { lineMetres: 0.03, dotMetres: 0, smallestDot: 0, opacity: 0.75 },
  stand: { font: `600 21px ${DISPLAY}`, line: 1.6, chosenLine: 2.6 },
  labels: {
    weight: 600, family: DISPLAY, background: '#16181ae0', corner: 1 / 7,
    namesEveryone: false, hasNamePlates: true, avoidsPlayers: true, namePlate: '#16181ae0', isUppercase: true,
    nameRems: 0.9, nameOpacity: 1,
  },
  // away from the accent, which is purple
  otherColours: ['#a9c4ff', '#ffb3a7', '#9fe0d6', '#d7e08a', '#c4c8cf', '#c79a6b', '#5f9ea0'],
  footColour: '#f5c518', // chalk yellow; `--ball` in show.css is the same
  limbRadius: 0.03, // metres, of every limb: plain lines as in the 3D of live.html
  smallestBallInMove: 5.5,
};

// Whether the page has the look it had before.
export const isClassic = setting('style') === 'classic';

export const THEME = isClassic ? CLASSIC : NEW;
