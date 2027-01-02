// The one rule for a ball that was not measured but worked out from its flight, for every page: such a ball is drawn hollow, and
// the way to and from such a point dashed.
export type BallKind = 'measured' | 'fitted';
// A point's in a file: an interpolated one lies on the way between its neighbors, where the views gave an impossible place.
export type PointKind = BallKind | 'interpolated';

// Returns what the ball is between two points that follow one another: measured only if both of them were.
export const kindBetween = (before: PointKind, after: PointKind): BallKind => (before === 'measured' && after === 'measured' ? 'measured' : 'fitted');
export const FITTED_WORDS = 'Ball worked out from its flight, not measured';
