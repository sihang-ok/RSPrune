const contents = document.querySelector('.contents');
const disclosure = contents.querySelector('details');
const contentsCurrent = contents.querySelector('.contents-current');
const compactContents = window.matchMedia('(max-width: 940px)');
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const readingProgress = document.querySelector('.reading-progress span');
const navigationStatus = document.querySelector('.navigation-status');
const sectionLinks = Array.from(contents.querySelectorAll('a[href^="#"]'), (link) => ({
  link,
  section: document.getElementById(link.hash.slice(1)),
}));
let currentLink = null;
let frame = null;
let navigation = null;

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
  if (!navigation) {
    contentsCurrent.textContent = nextLink?.textContent || '';
    navigationStatus.textContent = nextLink?.textContent || '';
  }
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
contents.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && compactContents.matches && disclosure.open) {
    disclosure.open = false;
    disclosure.querySelector('summary').focus();
  }
});

function stopNavigation() {
  if (!navigation) return;
  cancelAnimationFrame(navigation.frame);
  navigation = null;
  document.documentElement.removeAttribute('data-navigating');
  contents.querySelector('[data-going]')?.removeAttribute('data-going');
  contentsCurrent.textContent = currentLink?.textContent || '';
  navigationStatus.textContent = currentLink?.textContent || '';
}

function showSectionArrival(section) {
  if (reducedMotion.matches || !section.animate) return;
  const highlightTarget = section.matches('section') ? section : section.querySelector('.hero');
  if (!highlightTarget) return;
  highlightTarget.animate([
    { outline: '3px solid #75a9e8', outlineOffset: '4px', backgroundColor: '#e7f1ff' },
    { outline: '0px solid transparent', outlineOffset: '8px', backgroundColor: getComputedStyle(highlightTarget).backgroundColor },
  ], { duration: 1400, easing: 'ease-out' });
  const visibleContent = highlightTarget.querySelectorAll('.section-head, .paper-figure, .table-scroll, .comparison-grid, .prose, .bib');
  let delay = 0;
  for (const content of visibleContent) {
    const bounds = content.getBoundingClientRect();
    if (bounds.bottom <= 0 || bounds.top >= window.innerHeight) continue;
    content.animate([
      { opacity: 0.15, transform: 'translateY(28px)' },
      { opacity: 1, transform: 'translateY(0)' },
    ], { duration: 850, delay, easing: 'cubic-bezier(.16,1,.3,1)' });
    delay += 100;
  }
}

function navigateToSection(target, hash) {
  stopNavigation();
  if (compactContents.matches) disclosure.open = false;
  const offset = parseFloat(getComputedStyle(target).scrollMarginTop) || 0;
  const scrollLimit = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
  const targetTop = window.scrollY + target.getBoundingClientRect().top - offset;
  const destination = Math.max(0, Math.min(scrollLimit, targetTop));
  if (window.location.hash !== hash) history.pushState(null, '', hash);
  if (reducedMotion.matches || Math.abs(destination - window.scrollY) < 2) {
    window.scrollTo({ top: destination, behavior: 'instant' });
    target.focus({ preventScroll: true });
    showSectionArrival(target);
    scheduleSectionUpdate();
    return;
  }
  const start = window.scrollY;
  const duration = Math.min(1200, Math.max(750, Math.abs(destination - start) * 0.18));
  const startedAt = performance.now();
  const targetLink = sectionLinks.find(({ section }) => section === target)?.link;
  targetLink?.setAttribute('data-going', '');
  const destinationLabel = 'Going to ' + (targetLink?.textContent || 'top');
  navigationStatus.textContent = destinationLabel;
  contentsCurrent.textContent = destinationLabel;
  document.documentElement.setAttribute('data-navigating', '');
  const activeNavigation = { frame: null };
  navigation = activeNavigation;
  function step(now) {
    if (navigation !== activeNavigation) return;
    const progress = Math.min(1, (now - startedAt) / duration);
    const eased = progress < 0.5
      ? 4 * progress * progress * progress
      : 1 - Math.pow(-2 * progress + 2, 3) / 2;
    window.scrollTo({ top: start + (destination - start) * eased, behavior: 'instant' });
    if (progress < 1) {
      activeNavigation.frame = requestAnimationFrame(step);
      return;
    }
    stopNavigation();
    target.focus({ preventScroll: true });
    showSectionArrival(target);
    scheduleSectionUpdate();
  }
  activeNavigation.frame = requestAnimationFrame(step);
}

document.addEventListener('click', (event) => {
  const link = event.target.closest('a[href^="#"]');
  if (!link || event.defaultPrevented || event.button !== 0
    || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  const target = document.getElementById(link.hash.slice(1));
  if (!target || target.id === 'main') return;
  event.preventDefault();
  navigateToSection(target, link.hash);
});
window.addEventListener('wheel', stopNavigation, { passive: true });
window.addEventListener('touchstart', stopNavigation, { passive: true });
window.addEventListener('pointerdown', stopNavigation, { passive: true });
window.addEventListener('popstate', stopNavigation);
window.addEventListener('resize', stopNavigation);
window.addEventListener('keydown', (event) => {
  if (['ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End', ' ', 'Escape'].includes(event.key)) stopNavigation();
});
reducedMotion.addEventListener('change', () => {
  if (!reducedMotion.matches) return;
  stopNavigation();
  document.getAnimations().forEach((animation) => animation.cancel());
});

if ('IntersectionObserver' in window && !reducedMotion.matches) {
  const contentObserver = new IntersectionObserver((entries, observer) => {
    for (const { isIntersecting, target } of entries) {
      if (!isIntersecting) continue;
      if (!reducedMotion.matches) target.classList.add('is-entering');
      observer.unobserve(target);
    }
  }, { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });
  const revealTargets = document.querySelectorAll(
    '.section-head, .prose, .paper-figure, .pilot-findings, .method-steps, .table-scroll, .comparison-grid, .bib'
  );
  for (const target of revealTargets) {
    if (target.getBoundingClientRect().top >= window.innerHeight) contentObserver.observe(target);
  }
}

function animateComparison(element) {
  if (reducedMotion.matches || !element.animate) return;
  element.animate([
    { opacity: 0.1, transform: 'translateY(14px) scale(.98)' },
    { opacity: 1, transform: 'translateY(0) scale(1)' },
  ], { duration: 550, easing: 'cubic-bezier(.16,1,.3,1)' });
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
