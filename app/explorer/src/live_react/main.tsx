// Starts the React version of the live page: live.html?page=react.
import { createRoot } from 'react-dom/client';
import { LivePage } from './LivePage.js';
import howStyle from './how_it_ran.css?inline';
import frameStyle from './live_react.css?inline';
import { loadPageKit } from './page_kit.js';
import { PageBoundary, PageStopped } from './PageBoundary.js';
import { messageOf } from '../show/type_helpers.js';

const style = document.createElement('style');
style.textContent = frameStyle + howStyle;
document.head.append(style);
const root = document.createElement('div');
root.id = 'root';
document.body.replaceChildren(root); // live.html holds the elements of the other version
delete document.body.dataset.phase; // that is on the page's own element
document.body.dataset.layout = 'shots'; // live.css writes the cards in full only then
const page = createRoot(root);
try {
  const kit = await loadPageKit();
  page.render(<PageBoundary><LivePage kit={kit} /></PageBoundary>);
} catch (problem) { page.render(<PageStopped problem={`The server gave no answer: ${messageOf(problem)}`} />); }
