// The page of a comparison that shows single pictures: one large picture at a time, what a model made of
// it alone, what several cameras together say, and the numbers. The arrows go from one to the next.
import { seekTo } from './angle_strip.js';
import { INTO_FRAME } from './constants.js';
import { COLOUR, drawExample } from './example_drawing.js';
import { byId, drawingOn, element } from './page_parts.js';
import { useTitleInMenu } from './run_menu.js';
import type { Comparison, JointsOnPicture, PictureExample, SceneModel } from './scene_model.js';
import { changeSetting, setting } from './settings.js';

// Returns the pictures of the examples, taken from the video one after another.
async function takePictures(
  examples: readonly PictureExample[], { address, framesPerSecond }: SceneModel['video'],
): Promise<ImageBitmap[]> {
  const video = element('video', { src: address, muted: true, preload: 'auto' });
  const pictures: ImageBitmap[] = [];
  for (const { frame } of examples) {
    await seekTo(video, (frame + INTO_FRAME) / framesPerSecond);
    pictures.push(await createImageBitmap(video));
  }
  video.removeAttribute('src'); // lets the browser drop the copy
  video.load();
  return pictures;
}

// Returns one of the two large numbers, in the colour of its joints.
function figureOf({ name, figure }: JointsOnPicture, colour: string): HTMLElement {
  const box = element(
    'figure', {},
    element('h3', { textContent: name }),
    element('b', { textContent: figure.value }),
    element('figcaption', { textContent: figure.label }),
  );
  box.style.setProperty('--colour', colour);
  return box;
}

// Returns the words beside a picture.
function wordsOf(example: PictureExample): HTMLElement[] {
  return [
    element('h2', { textContent: example.title }),
    figureOf(example.onePicture, COLOUR.onePicture),
    figureOf(example.severalViews, COLOUR.severalViews),
    ...example.lines.map((textContent) => element('p', { textContent })),
  ];
}

// Draws a picture as sharp as the screen can show it.
function drawOn(canvas: HTMLCanvasElement, picture: ImageBitmap, example: PictureExample): void {
  const { clientWidth: width, clientHeight: height } = canvas;
  const context = drawingOn(canvas);
  canvas.width = Math.round(width * devicePixelRatio);
  canvas.height = Math.round(height * devicePixelRatio);
  context.scale(canvas.width / width, canvas.height / height);
  drawExample(context, picture, example, { width, height });
}

// Shows the examples in place of the 3D and its controls.
export async function showExamples(
  { examples, lines }: Comparison, { title, video }: SceneModel,
): Promise<void> {
  document.body.classList.add('examples');
  byId('title').textContent = 'One picture, or several cameras';
  useTitleInMenu(title);
  const canvas = element('canvas');
  const words = element('div', { className: 'words' });
  const count = element('output');
  const back = element('button', { type: 'button', textContent: '\u2190', ariaLabel: 'Previous example' });
  const on = element('button', { type: 'button', textContent: '\u2192', ariaLabel: 'Next example' });
  const notes = lines.map((textContent) => element('p', { textContent }));
  document.body.append(element(
    'section', { id: 'examples' }, canvas, words,
    element('footer', {}, element('nav', {}, back, count, on), element('div', {}, ...notes)),
  ));

  const pictures = await takePictures(examples, video);
  let shown = Math.min(Math.max(Number(setting('example')) || 1, 1), examples.length) - 1;
  const show = (index: number) => {
    shown = (index + examples.length) % examples.length;
    changeSetting('example', shown + 1);
    count.textContent = `${shown + 1} of ${examples.length}`;
    words.replaceChildren(...wordsOf(examples[shown]));
    drawOn(canvas, pictures[shown], examples[shown]);
  };
  back.onclick = () => show(shown - 1);
  on.onclick = () => show(shown + 1);
  addEventListener('resize', () => show(shown));
  addEventListener('keydown', ({ key, target }) => {
    if (target instanceof HTMLSelectElement) return; // the menus use the arrows themselves
    if (key === 'ArrowLeft') show(shown - 1);
    if (key === 'ArrowRight') show(shown + 1);
  });
  show(shown);
}
