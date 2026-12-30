// Starts the explainer: live.html?page=story#RUN.
import { createRoot } from 'react-dom/client';
import { PageBoundary } from '../live_react/PageBoundary.js';
import storyStyle from './story.css?inline';
import { StoryPage } from './StoryPage.js';

const style = document.createElement('style');
style.textContent = storyStyle;
document.head.append(style);
const root = document.createElement('div');
root.id = 'root';
document.body.replaceChildren(root); // live.html holds the elements of the live page
document.getElementById('first-paint')?.remove();
document.body.className = 'story';
delete document.body.dataset.phase;
document.title = '3D build-up';
createRoot(root).render(<PageBoundary><StoryPage /></PageBoundary>);
