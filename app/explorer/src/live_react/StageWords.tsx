// The words on a 3D stage: one large number in the corner, small notes under it, and a row of figures beside it.
import type { StageWords as Words } from '../live/stage_words.js';

export function StageWords({ words: { big, figures, notes } }: { readonly words: Words }) {
  return (
    <div id="stagewords">
      <div>
        {big && <p className="big"><b>{big.value}</b> {big.name}</p>}
        {notes.map((note) => <p key={note}>{note}</p>)}
      </div>
      {figures.map(({ value, name }) => <p key={name} className="figure"><b>{value}</b> {name}</p>)}
    </div>
  );
}
