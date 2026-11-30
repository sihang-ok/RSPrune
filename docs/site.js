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
  const name = baseline.selectedOptions[0].textContent;
  baselineHeading.textContent = name;
  for (const { kind, description, image, link } of baselineImages) {
    const path = 'assets/' + baseline.value + '-' + kind + '.webp';
    image.src = path;
    image.alt = name + ' ' + description + ' at 90% pruning.';
    link.href = path;
  }
}

const ratio = document.getElementById('benchmark-ratio');
const budgetGroups = document.querySelectorAll('tbody[data-budget]');
const benchmarkCaption = document.getElementById('benchmark-caption');

function updateBenchmark() {
  for (const group of budgetGroups) {
    group.hidden = group.dataset.budget !== ratio.value;
  }
  benchmarkCaption.textContent = 'Accuracy and efficiency at ' + ratio.value
    + '% pruning and for the unpruned baseline';
}

baseline.addEventListener('change', updateBaseline);
ratio.addEventListener('change', updateBenchmark);
updateBaseline();
updateBenchmark();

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
