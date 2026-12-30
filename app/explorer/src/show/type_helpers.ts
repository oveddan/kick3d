// Small helpers that tell the compiler what the code knows already.

type Falsy = null | undefined | false | '' | 0;

// Whether there is a value. For filter(): unlike filter(Boolean), it takes the empty ones out of the type.
export const isTruthy = <Value>(value: Value): value is Exclude<Value, Falsy> => Boolean(value);

// Returns a value that has to be there by the logic around it; if it is not, that logic is broken.
export function present<Value>(value: Value): NonNullable<Value> {
  if (value === null || value === undefined) throw new Error('A value the page relies on is missing');
  return value;
}

// Returns what went wrong, as text: in JavaScript anything can be thrown.
export const messageOf = (problem: unknown): string => (
  problem instanceof Error ? problem.message : String(problem)
);

// Returns the keys of one of the page's own tables. Two casts, here and below: the library says "any
// text", since an object may have more keys than its type; these tables are written out in the code.
export const keysOf = <Table extends object>(table: Table) => (
  Object.keys(table) as (keyof Table & string)[]
);

// Returns the entries of one of the page's own tables.
export const entriesOf = <Table extends object>(table: Table) => (
  Object.entries(table) as [keyof Table & string, Table[keyof Table & string]][]
);
