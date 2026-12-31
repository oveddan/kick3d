// Whether the panel with the numbers is on the page, beside the picture.

// In the new look only where the viewer asks for it; the classic look has it always.
export function areNumbersShown({ isInClassicLook, showsNumbers }: {
  readonly isInClassicLook: boolean; readonly showsNumbers: boolean;
}): boolean {
  return isInClassicLook || showsNumbers;
}

// Returns the element after which the button back to the whole move stands: the panel's hint, whose place it
// takes, or, while the panel is hidden, the title at the head of the chart.
export const placeOfWayBack = (isPanelShown: boolean) => (isPanelShown ? 'story-hint' : 'story-title');
