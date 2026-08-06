import { useEffect, useRef } from "react";

/**
 * The keyboard and focus behaviour every modal in this app owes its user.
 *
 * Written once because it was, briefly, written zero times: four of the five
 * dialogs could only be dismissed by finding the ✕ with a mouse, and opening one
 * left the keyboard focus behind it on whatever had been clicked. Both are the
 * kind of thing that never shows up in a screenshot and makes the app unusable
 * without a pointer.
 *
 * Three behaviours, and no more:
 *
 * **Escape closes.** The one shortcut every modal on the web is expected to
 * honour. Bound on the document rather than the dialog, so it works before
 * anything inside has been focused.
 *
 * **Focus moves in, and comes back out.** On open, focus lands on the dialog
 * itself; on close it returns to whatever opened it, so a keyboard user is not
 * dropped at the top of the page after dismissing a confirmation.
 *
 * **Tab is kept inside.** A dialog whose Tab key walks off into the page behind
 * it is a dialog that only looks modal — the reader can drive controls they
 * cannot see. Cycling at both ends is what makes the overlay real.
 *
 * Deliberately not a focus-trap library, and deliberately not `<dialog>`: the
 * native element brings a top-layer backdrop and its own dismissal semantics
 * that would have to be undone to match the rest of these screens.
 */
export function useDialog<T extends HTMLElement>(onClose: () => void) {
  const ref = useRef<T>(null);

  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    ref.current?.focus();

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.stopPropagation();
        onClose();
        return;
      }
      if (event.key !== "Tab" || !ref.current) return;

      // Queried per keypress rather than cached: a dialog's controls change as
      // it is used — a confirmation replaces one button with two — and a list
      // captured on mount would send Tab to an element no longer on screen.
      const focusable = ref.current.querySelectorAll<HTMLElement>(
        'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
      );
      if (!focusable.length) return;

      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      const active = document.activeElement;

      if (event.shiftKey && (active === first || active === ref.current)) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && active === last) {
        event.preventDefault();
        first.focus();
      }
    };

    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      // Guarded: the opener may have been removed by the very action that closed
      // the dialog — deleting a dataset unmounts the card its button was on.
      if (opener?.isConnected) opener.focus();
    };
  }, [onClose]);

  return ref;
}
