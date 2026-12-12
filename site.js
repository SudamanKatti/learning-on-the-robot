// Pause the other demonstrations when a viewer starts a clip.
const demos = Array.from(document.querySelectorAll('video'));
for (const demo of demos) {
  demo.addEventListener('play', () => {
    for (const other of demos) if (other !== demo) other.pause();
  });
}
