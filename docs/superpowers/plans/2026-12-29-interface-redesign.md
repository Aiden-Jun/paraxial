# Interface Redesign Implementation Plan

**Goal:** Rebuild the web page around the photo, with halftone animation while searching.
**Architecture:** `app.js` owns state and text, `motion.js` owns the two canvases
(`Halftone`, `Globe`). The `text` progress event carries the sign positions.
**Spec:** docs/superpowers/specs/2026-12-29-interface-redesign-design.md

## Review Focus
- Map code throws or tiles fail: evidence and headline still show.
- No signs in the photo: the lens still roams.
- Offline: globe with pin, no tile requests.
- Unknown location: no pin, still lists possible places.
- Result address from an old server run: a message, and the opening screen.

## Tasks
- [ ] 1. `Event.lines: list[TextLine]`, filled only when `text` finishes. Test in `test_pipeline.py`.
- [ ] 2. Serve `motion.js`. Test in `test_server.py`.
- [ ] 3. `tests/test_page.py`: headless Chrome opens `/#id` for street, unknown, offline and
      expired results, and checks headline, evidence and map pin. Skipped without Chrome.
- [ ] 4. `motion.js`, `index.html`, `style.css`, `app.js`.
- [ ] 5. Full run on a real photo; look at every state, on desktop and phone sizes.
