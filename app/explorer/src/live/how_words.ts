// The words of the view "How it ran". All of them stand here, to be edited in one place.

// Why a step runs on this laptop and not at Roboflow: the number on its bar, and one sentence for the legend.
export const REASONS = {
  1: { title: 'No video input', sentence: 'A hosted Workflow cannot open a video, so the laptop reads it and cuts the frames.' },
  2: { title: 'Model not hostable', sentence: 'The pitch-line networks and ViTPose are not Roboflow model types.' },
  // Measured 29 December, eight clips, three hosted calls each, same answers: the body solver takes 0.5 to 1.0 s on this
  // laptop and 2.3 to 7.6 s as the hosted Workflow kick3d-body-solver. Slowest hosted call seen: 9.1 s; the run waits 10 s.
  3: { title: 'Faster here', sentence: 'The same Workflow runs at Roboflow too, 4 to 13 times slower.' },
} as const;
export type ReasonNumber = keyof typeof REASONS;
export const REASON_NUMBERS: readonly ReasonNumber[] = [1, 2, 3];

export const LANE_WORDS = { roboflow: 'Roboflow', laptop: 'This laptop' } as const;
export type Lane = keyof typeof LANE_WORDS;

export const NOT_A_WORKFLOW = 'not a Workflow yet';
export const CONDUCTOR = 'A script here decides what runs next';
export const START_UP = 'Start-up'; // from the drop to the first call
export const MARKER_WORDS = {
  contact: 'First contact picture', body: 'First 3D body', kick: 'Kick done', whole: 'Whole move done', wholeRefused: 'Whole move refused',
} as const;
export const START_UNKNOWN = 'Striped start: not recorded. \u201cUp to\u201d counts from the step before.';
export const TIMES_UNKNOWN = 'The step times of this run were not recorded.';
export const NOTHING_YET = 'Nothing has run yet.';
