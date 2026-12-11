# Appendix F. From a pointer event to a GUI update {#appendix-f .unnumbered}

Consider a slider placed over a selectable object. The application must know which control received the press, keep the same slider active as the pointer moves outside its bounds, and show the new value. The scene must also decide whether this press should select the object behind it.

**From widget to rectangle.** The application describes a panel and its children. Layout resolves anchors, sizing and offsets into screen-space rectangles. Those rectangles connect the input side of the GUI to its visual placement. A resize is a useful diagnostic: the clickable region and the drawn control should move together.

**From pointer to state.** Hit testing uses the pointer position to locate a control. Drag capture associates subsequent motion with the pressed widget until release. A slider value change raises an event the application can translate into a world action. Raw input also records the press. A scene picking handler consults `engine.gui.pointer_over_gui` to avoid acting on a click meant for a control.

**From state to display.** On desktop the GUI painter and GUI pass draw the interface over the scene. The browser export represents supported widgets as HTML and synchronizes their displayed state. Compare an actual press, drag and release on each target. Inspect the event sequence, final value and selected scene object as well as the image.

Source landmarks: `src/manifoldx/gui/layout.py`, `hit_test.py`, `bridge.py`, `painter.py`, `crates/manifoldx-render/src/gui_pass.rs` and `src/manifoldx/web/js/gui.js`.
