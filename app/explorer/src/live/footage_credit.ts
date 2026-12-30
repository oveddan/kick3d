// Where a run's footage comes from: the original on YouTube, from the path that the clip is kept under. What is not known gets no credit.
export interface Credit {
  readonly address: string;
  readonly name: string | null; // short, for the page
  readonly title: string | null; // in full
}

const NOT_NAMED_BY_ID: Readonly<Partial<Record<string, string>>> = { 'pulisic-bicycle-kick': 'bM_RcEnE_9c' }; // files right under video/
interface KnownFootage { readonly startsAt?: number; readonly name?: string; readonly title?: string } // startsAt: the second of the original that the clip begins at
const KNOWN: Readonly<Partial<Record<string, KnownFootage>>> = { // by the folder, or the file, that the clip is in
  'OfxGQEaQDvc-goal': { startsAt: 116, name: 'Milan vs. Como, CBS Sports Golazo', title: 'Milan vs. Como: Extended Highlights | Serie A, CBS Sports Golazo' },
  'dC6DwrxLmkA-goal': { startsAt: 1020, name: 'Milan vs. Frosinone, Serie A', title: 'MILAN-FROSINONE 5-1 | EXTENDED HIGHLIGHTS | SERIE A 2026/27, Serie A' },
  'dC6DwrxLmkA-goal-trimmed': { startsAt: 1035, name: 'Milan vs. Frosinone, Serie A', title: 'MILAN-FROSINONE 5-1 | EXTENDED HIGHLIGHTS | SERIE A 2026/27, Serie A' },
  'dC6DwrxLmkA-goal-long': { startsAt: 1035, name: 'Milan vs. Frosinone, Serie A', title: 'MILAN-FROSINONE 5-1 | EXTENDED HIGHLIGHTS | SERIE A 2026/27, Serie A' },
};
const ID_FOLDER = /^([\w-]{11})(?:-[\w-]+)?$/; // the original's id, and for a cut of it a name behind that

// Returns the credit for a video at /video/ID/FILE.mp4 or /video/FILE.mp4; null where the original is not known.
export function creditOf(path: string | null | undefined): Credit | null {
  const [folder, file] = /^\/?video\/([^?#]+)$/.exec(path ?? '')?.[1]?.split('/') ?? [];
  if (!folder) return null;
  const name = file === undefined ? folder.replace(/(\.sound)?\.mp4$/, '') : folder;
  const id = file === undefined ? NOT_NAMED_BY_ID[name] : ID_FOLDER.exec(name)?.[1];
  if (!id) return null;
  const { startsAt, name: shortName, title } = KNOWN[name] ?? {};
  return { address: `https://www.youtube.com/watch?v=${id}${startsAt ? `&t=${startsAt}s` : ''}`, name: shortName ?? null, title: title ?? null };
}
