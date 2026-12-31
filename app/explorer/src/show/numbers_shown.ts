// Whether the panel with the numbers is on the page, beside the picture.

// In the new look only where the viewer asks for it; the classic look has it always.
export function areNumbersShown({ isInClassicLook, showsNumbers }: {
  readonly isInClassicLook: boolean; readonly showsNumbers: boolean;
}): boolean {
  return isInClassicLook || showsNumbers;
}
