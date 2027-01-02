// The types of a file in the format kick3d-scene, version 1. What each field means is in
// app/scene_format/README.md, and the one list of the fields is app/scene_format/fields.py: whoever changes that
// one changes this one. Only scene_file.ts reads such a file.
//
// Metres and seconds; time 0 is the foot meeting the ball at the shot. `null` means not known. Lists
// described as "one for each time" run side by side with the `times` next to them.
import type { PointKind } from './ball_kind.js';
import type { Camera, Place } from './space.js';

export type FileVerdict = 'good' | 'rough' | 'refused';
export type FileFoot = 'left' | 'right';
type FileBody = readonly (Place | null)[]; // one for each of `joint_names`

export interface SceneFile {
  readonly format: 'kick3d-scene';
  readonly version: number;
  readonly name: string;
  readonly title: string;
  readonly kind?: 'comparison'; // left out: a kick or a move
  readonly captions?: FileCaptions; // of a comparison, and only there
  readonly examples?: readonly FileExample[]; // of a comparison: shown in place of the 3D
  readonly made: FileOrigin;
  readonly units: string;
  readonly axes: string;
  readonly time_zero: string;
  readonly video: FileVideo;
  readonly joint_names: readonly string[];
  readonly players: readonly FilePlayer[];
  readonly ball: FileBall | null;
  readonly events: readonly FileEvent[];
  readonly views: readonly FileView[];
  readonly sound_shot: number;
  readonly quality: FileQuality;
}

// What a comparison says on the screen.
export interface FileCaptions {
  readonly figures: readonly { readonly value: string; readonly label: string }[];
  readonly lines: readonly string[];
}

// Joints on one picture: x and y in the video's pixels, by the joint's name.
type FilePictureJoints = Readonly<Record<string, readonly [x: number, y: number]>>;

// One picture, with the joints of a single model and those of several cameras on it.
export interface FileExample {
  readonly title: string;
  readonly shot: number;
  readonly frame: number;
  readonly one_picture: { readonly name: string; readonly joints: FilePictureJoints };
  readonly several_views: { readonly name: string; readonly joints: FilePictureJoints };
  readonly hand_marks: FilePictureJoints;
  readonly wrong_joints: readonly string[]; // of `one_picture`: to be ringed
  readonly figures: readonly { readonly value: string; readonly label: string }[]; // of each of the two
  readonly lines: readonly string[];
}

export interface FileOrigin {
  readonly how: 'live run' | 'built offline';
  readonly date: string; // of the source, year-month-day
  readonly source: string; // the run or the scene
  readonly by_hand: readonly string[]; // what a person chose, in sentences
}

export interface FileVideo {
  readonly path: string; // from the project folder
  readonly fps: number;
  readonly width: number;
  readonly height: number;
  readonly frames: number;
}

export interface FilePlayer {
  readonly id: string;
  readonly role: string;
  readonly name: string | null;
  readonly team: string | null;
  readonly shirt_number: number | null;
  readonly kicking_foot: FileFoot | null;
  readonly kicking_foot_from?: 'swing and sight lines to the ball'; // left out: from the kick itself
  readonly times: readonly number[]; // empty for a player whose 3D was refused
  readonly joints: readonly FileBody[]; // one for each time
  readonly toes: Readonly<Record<FileFoot, readonly (Place | null)[]>> | null;
  readonly support: readonly (readonly number[])[] | null; // how many views measured each joint
  readonly score: readonly (readonly (number | null)[])[] | null; // the pose model's own, 0 to 1
  readonly miss_cm: readonly (number | null)[] | null;
  // joints, by number, that are where they are because the ball was there: not measured
  readonly placed_from_ball?: readonly { readonly joint: number; readonly from: number; readonly to: number }[];
  readonly toe_support?: Readonly<Record<FileFoot, readonly number[]>> | null;
  readonly verdict: FileVerdict;
  readonly why: readonly string[];
  readonly doubtful: readonly string[]; // joints not to trust at contact
}

export interface FileBall {
  readonly points: readonly FileBallPoint[];
  readonly filled?: readonly Omit<FileBallPoint, 'kind'>[]; // only to be drawn: no number may come from them
  readonly speed_off_foot: FileBallSpeed;
}

export interface FileBallPoint {
  readonly t: number;
  readonly xyz: Place;
  readonly kind: PointKind;
}

export interface FileBallSpeed {
  readonly metres_per_second: number | null;
  readonly verdict: FileVerdict | null; // null: never judged
  readonly show: boolean; // whether a page may show it
  readonly why: readonly string[];
}

export interface FileEvent {
  readonly name: string;
  readonly t: number;
  readonly player: string | null; // an `id`
}

export interface FileView {
  readonly shot: number;
  readonly title: string;
  readonly first_frame: number; // of the whole shot, as `last_frame`
  readonly last_frame: number;
  readonly contact_frame: number;
  readonly speed: number; // seconds of the kick in one second of video
  readonly used: boolean; // whether the 3D was made with it
  readonly why: readonly string[]; // it was not
  readonly times: readonly number[];
  readonly frames: readonly (number | null)[]; // one for each time
  readonly cameras: readonly (Camera | null)[]; // one for each time
  // by player: the pixels from his drawn joints to those found in the picture, one for each time
  readonly fit_px: Readonly<Record<string, readonly (number | null)[]>>;
}

// Notes of the source, in its own shape. The page takes one from it: the ball speed's plus or minus.
export interface FileQuality {
  readonly ball?: { readonly launch?: { readonly give_ms?: number | null } | null } | null;
}

// A part of a file as it comes off the network, before anybody has checked it: any field may be missing
// or null, and a list may have any length. Whoever takes a field has to say what happens without it.
export type Unchecked<Part> = Part extends readonly (infer Entry)[]
  ? readonly Unchecked<Entry>[]
  : Part extends object
    ? { readonly [Field in keyof Part]?: Unchecked<Part[Field]> | null }
    : Part;
