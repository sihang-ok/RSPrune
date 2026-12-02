const contents = document.querySelector('.contents');
const disclosure = contents.querySelector('details');
const contentsCurrent = contents.querySelector('.contents-current');
const compactContents = window.matchMedia('(max-width: 940px)');
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const readingProgress = document.querySelector('.reading-progress span');
const sectionLinks = Array.from(contents.querySelectorAll('a[href^="#"]'), (link) => ({
  link,
  section: document.getElementById(link.hash.slice(1)),
}));
let currentLink = null;
let frame = null;

function updateCurrentSection() {
  frame = null;
  const anchorOffset = parseFloat(getComputedStyle(sectionLinks[0].section).scrollMarginTop);
  const atBottom = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
  const scrollRange = document.documentElement.scrollHeight - window.innerHeight;
  const progress = scrollRange > 0 ? Math.min(1, window.scrollY / scrollRange) : 0;
  readingProgress.style.transform = 'scaleX(' + progress + ')';
  const readingLine = atBottom
    ? window.innerHeight * 0.6
    : Math.max(anchorOffset + 20, Math.min(180, window.innerHeight * 0.2));
  contents.toggleAttribute('data-visible', sectionLinks[0].section.getBoundingClientRect().top < window.innerHeight * 0.75);
  let nextLink = null;
  for (const { link, section } of sectionLinks) {
    if (section.getBoundingClientRect().top > readingLine) break;
    nextLink = link;
  }
  if (nextLink === currentLink) return;
  currentLink?.removeAttribute('aria-current');
  nextLink?.setAttribute('aria-current', 'location');
  contentsCurrent.textContent = nextLink?.textContent || '';
  currentLink = nextLink;
}

function scheduleSectionUpdate() {
  if (frame === null) frame = requestAnimationFrame(updateCurrentSection);
}

function updateContentsLayout() {
  disclosure.open = !compactContents.matches;
  scheduleSectionUpdate();
}

contents.dataset.enhanced = '';
compactContents.addEventListener('change', updateContentsLayout);
updateContentsLayout();
window.addEventListener('resize', scheduleSectionUpdate);
window.addEventListener('scroll', scheduleSectionUpdate, { passive: true });
window.addEventListener('hashchange', scheduleSectionUpdate);
window.addEventListener('load', scheduleSectionUpdate);
document.fonts?.ready.then(scheduleSectionUpdate);
contents.addEventListener('click', (event) => {
  if (compactContents.matches && event.target.closest('a')) disclosure.open = false;
});
contents.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && compactContents.matches && disclosure.open) {
    disclosure.open = false;
    disclosure.querySelector('summary').focus();
  }
});

if ('IntersectionObserver' in window && !reducedMotion.matches) {
  const contentObserver = new IntersectionObserver((entries, observer) => {
    for (const { isIntersecting, target } of entries) {
      if (!isIntersecting) continue;
      if (!reducedMotion.matches) target.classList.add('is-entering');
      observer.unobserve(target);
    }
  }, { threshold: 0.06 });
  const revealTargets = document.querySelectorAll(
    '.section-head, .prose, .paper-figure, .pilot-findings, .method-steps, .table-scroll, .comparison-grid, .bib'
  );
  for (const target of revealTargets) {
    if (target.getBoundingClientRect().top >= window.innerHeight) contentObserver.observe(target);
  }
}

function animateComparison(element) {
  if (reducedMotion.matches || !element.animate) return;
  element.animate([{ opacity: 0.72 }, { opacity: 1 }], { duration: 200, easing: 'ease-out' });
}

const baseline = document.getElementById('baseline-method');
const baselineHeading = document.getElementById('baseline-heading');
const baselineImages = [
  { kind: 'tokens', description: 'retained visual tokens' },
  { kind: 'attention', description: 'attention map' },
].map(({ kind, description }) => ({
  kind,
  description,
  image: document.getElementById('baseline-' + kind),
  link: document.getElementById('baseline-' + kind + '-link'),
}));

function updateBaseline() {
  const selected = baseline.querySelector('input:checked');
  const name = selected.nextElementSibling.textContent;
  baselineHeading.textContent = name;
  for (const { kind, description, image, link } of baselineImages) {
    const path = 'assets/' + selected.value + '-' + kind + '.webp';
    image.src = path;
    image.alt = name + ' ' + description + ' at 90% pruning.';
    link.href = path;
  }
}

const ratio = document.getElementById('benchmark-ratio');
const budgetGroups = document.querySelectorAll('tbody[data-budget]');
const benchmarkCaption = document.getElementById('benchmark-caption');

function updateBenchmark() {
  const selectedRatio = ratio.querySelector('input:checked').value;
  for (const group of budgetGroups) {
    group.hidden = group.dataset.budget !== selectedRatio;
  }
  benchmarkCaption.textContent = 'Accuracy and efficiency at ' + selectedRatio
    + '% pruning and for the unpruned baseline';
}

baseline.addEventListener('change', updateBaseline);
for (const { image } of baselineImages) {
  image.addEventListener('load', () => animateComparison(image));
}
ratio.addEventListener('change', () => {
  updateBenchmark();
  animateComparison(document.querySelector('tbody[data-budget]:not([hidden])'));
});
updateBaseline();
updateBenchmark();

const evidenceView = document.getElementById('comparison-view');
const evidenceFigures = document.querySelectorAll('[data-evidence]');

function updateEvidenceView() {
  const selectedView = evidenceView.querySelector('input:checked').value;
  for (const figure of evidenceFigures) {
    figure.hidden = figure.dataset.evidence !== selectedView;
  }
}

evidenceView.addEventListener('change', () => {
  updateEvidenceView();
  animateComparison(document.querySelector('.comparison-grid'));
});
updateEvidenceView();

const figureDialog = document.querySelector('.figure-dialog');
if (figureDialog.showModal) {
  const previewImage = figureDialog.querySelector('img');
  const originalLink = figureDialog.querySelector('a');
  for (const figure of document.querySelectorAll('.paper-figure')) {
    const image = figure.querySelector('img');
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'button figure-zoom';
    button.textContent = 'Enlarge';
    button.setAttribute('aria-label', 'Enlarge ' + image.alt);
    button.addEventListener('click', () => {
      previewImage.src = image.currentSrc || image.src;
      previewImage.alt = image.alt;
      originalLink.href = previewImage.src;
      figureDialog.showModal();
    });
    figure.querySelector('figcaption').append(button);
  }
  figureDialog.querySelector('button').addEventListener('click', () => figureDialog.close());
  figureDialog.addEventListener('click', (event) => {
    const bounds = figureDialog.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX > bounds.right
      || event.clientY < bounds.top || event.clientY > bounds.bottom) figureDialog.close();
  });
}

const copyButton = document.querySelector('.copy-button');
if (navigator.clipboard) {
  copyButton.hidden = false;
  copyButton.addEventListener('click', async () => {
    const bibtex = document.getElementById('bibtex');
    const status = document.getElementById('copy-status');
    try {
      await navigator.clipboard.writeText(bibtex.textContent);
      copyButton.textContent = 'Copied';
      status.textContent = 'BibTeX copied.';
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(bibtex);
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = 'BibTeX selected for manual copying.';
    }
  });
}
