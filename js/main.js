/**
 * ============================================================================
 * ⚛️ EDPs CON COMPUTACIÓN CUÁNTICA — LÓGICA DE INTERACCIÓN CLIENTE (JS)
 * ----------------------------------------------------------------------------
 * - Filtrado en tiempo real por texto y etiquetas (`data-tags` / `data-filter`).
 * - Carga instantánea de cuadernos desde `window.NOTEBOOKS_DATA` (100% offline
 *   en `file://`) con fallback automático mediante `fetch()` en HTTP/HTTPS.
 * - Copia al portapapeles con retroalimentación visual.
 * ============================================================================
 */

let currentNotebookPythonCode = '';

/**
 * Normaliza texto eliminando tildes/diacríticos para búsqueda tolerante.
 * @param {string} value
 * @returns {string}
 */
function normalizeText(value) {
  return (value || '')
    .toString()
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .trim();
}

/**
 * Abre el modal interactivo y despliega el código Python del cuaderno seleccionado.
 * @param {string} filePath - Ruta relativa al archivo `.ipynb`
 * @param {string} fileName - Nombre exacto del archivo `.ipynb`
 */
function openNotebookModal(filePath, fileName) {
  const codeModal = document.getElementById('codeModal');
  const modalTitle = document.getElementById('modalTitle');
  const modalCodeView = document.getElementById('modalCodeView');
  const modalDownloadBtn = document.getElementById('modalDownloadBtn');

  if (!codeModal) return;

  modalTitle.textContent = `Vista previa: ${fileName}`;
  if (modalDownloadBtn) {
    modalDownloadBtn.href = filePath;
    modalDownloadBtn.setAttribute('download', fileName);
  }
  codeModal.classList.add('active');
  codeModal.setAttribute('aria-hidden', 'false');

  // 1. Base de datos embebida (garantía 100% offline bajo file://)
  if (window.NOTEBOOKS_DATA && window.NOTEBOOKS_DATA[fileName]) {
    currentNotebookPythonCode = window.NOTEBOOKS_DATA[fileName];
    modalCodeView.textContent = currentNotebookPythonCode;
    return;
  }

  // 2. Fallback mediante Fetch API cuando se sirve sobre HTTP/HTTPS
  currentNotebookPythonCode = '';
  modalCodeView.textContent = '# Cargando contenido del cuaderno...';
  fetch(filePath)
    .then(response => {
      if (!response.ok) throw new Error('No se pudo cargar el archivo.');
      return response.text();
    })
    .then(jsonText => {
      try {
        const notebook = JSON.parse(jsonText);
        let extractedCode = `# ====================================================================\n`;
        extractedCode += `# CUADERNO JUPYTER: ${fileName}\n`;
        extractedCode += `# ====================================================================\n\n`;

        if (notebook.cells && Array.isArray(notebook.cells)) {
          notebook.cells.forEach((cell, idx) => {
            const src = Array.isArray(cell.source) ? cell.source.join('') : (cell.source || '');
            if (cell.cell_type === 'code' && src.trim()) {
              extractedCode += `# --- Celda de Código #${idx + 1} ---\n${src}\n\n`;
            } else if (cell.cell_type === 'markdown' && src.trim()) {
              const commented = src.split('\n').map(l => `# ${l}`).join('\n');
              extractedCode += `# --- Explicación Teórica ---\n${commented}\n\n`;
            }
          });
        }
        currentNotebookPythonCode = extractedCode;
        modalCodeView.textContent = extractedCode;
      } catch (e) {
        currentNotebookPythonCode = jsonText;
        modalCodeView.textContent = jsonText;
      }
    })
    .catch(err => {
      modalCodeView.textContent =
        `# Vista previa sin servidor HTTP (${err.message}).\n` +
        `# Ejecuta course_quality_auditor.py --sync-js para generar js/notebooks_data.js\n` +
        `# o utiliza el botón "Descargar .ipynb" para abrir el cuaderno en Jupyter.`;
    });
}

document.addEventListener('DOMContentLoaded', () => {
  const searchInput = document.getElementById('searchInput');
  const tagButtons = document.querySelectorAll('.tag-btn');
  const presCards = document.querySelectorAll('.card-pres');
  const nbCards = document.querySelectorAll('.card-nb');
  const emptyNotebooksMsg = document.getElementById('emptyNotebooksMsg');

  const codeModal = document.getElementById('codeModal');
  const closeModalBtn = document.getElementById('closeModalBtn');
  const copyPythonBtn = document.getElementById('copyPythonBtn');

  let currentFilter = 'todos';

  function filterItems() {
    const query = normalizeText(searchInput ? searchInput.value : '');
    const activeTag = normalizeText(currentFilter);
    const showAll = !activeTag || activeTag === 'all' || activeTag === 'todos';

    presCards.forEach(card => {
      const tags = normalizeText(card.getAttribute('data-tags'));
      const text = normalizeText(card.textContent);
      const matchesTag = showAll || tags.includes(activeTag);
      const matchesQuery = !query || text.includes(query) || tags.includes(query);
      card.style.display = (matchesTag && matchesQuery) ? 'flex' : 'none';
    });

    let visibleNotebooks = 0;
    nbCards.forEach(card => {
      const tags = normalizeText(card.getAttribute('data-tags'));
      const text = normalizeText(card.textContent);
      const matchesTag = showAll || tags.includes(activeTag);
      const matchesQuery = !query || text.includes(query) || tags.includes(query);
      const isVisible = matchesTag && matchesQuery;
      card.style.display = isVisible ? 'flex' : 'none';
      if (isVisible) visibleNotebooks += 1;
    });

    if (emptyNotebooksMsg) {
      emptyNotebooksMsg.style.display = visibleNotebooks === 0 ? 'block' : 'none';
    }
  }

  if (searchInput) {
    searchInput.addEventListener('input', filterItems);
  }

  tagButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      tagButtons.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentFilter = btn.getAttribute('data-tags') || btn.getAttribute('data-filter') || 'todos';
      filterItems();
    });
  });

  function closeModal() {
    if (codeModal) {
      codeModal.classList.remove('active');
      codeModal.setAttribute('aria-hidden', 'true');
    }
  }

  if (closeModalBtn) {
    closeModalBtn.addEventListener('click', closeModal);
  }

  if (codeModal) {
    codeModal.addEventListener('click', (e) => {
      if (e.target === codeModal) closeModal();
    });
  }

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeModal();
  });

  if (copyPythonBtn) {
    copyPythonBtn.addEventListener('click', () => {
      const content = currentNotebookPythonCode || (document.getElementById('modalCodeView')?.textContent || '');
      if (content) {
        copyText(content, copyPythonBtn);
      }
    });
  }
});

/**
 * Copia texto al portapapeles con retroalimentación visual.
 * @param {string} text
 * @param {HTMLElement} btnElement
 */
function copyText(text, btnElement) {
  if (!navigator.clipboard) {
    const textArea = document.createElement('textarea');
    textArea.value = text;
    document.body.appendChild(textArea);
    textArea.select();
    try {
      document.execCommand('copy');
      showCopyFeedback(btnElement);
    } catch (err) {
      console.error('Error al copiar:', err);
    }
    document.body.removeChild(textArea);
    return;
  }

  navigator.clipboard.writeText(text).then(() => {
    showCopyFeedback(btnElement);
  }).catch(err => {
    console.error('Error al copiar texto:', err);
  });
}

function showCopyFeedback(btnElement) {
  if (!btnElement) return;
  const originalHTML = btnElement.innerHTML;
  btnElement.innerHTML = '<i class="fa-solid fa-check"></i> ¡Copiado!';
  btnElement.style.color = '#10b981';
  btnElement.style.borderColor = '#10b981';
  setTimeout(() => {
    btnElement.innerHTML = originalHTML;
    btnElement.style.color = '';
    btnElement.style.borderColor = '';
  }, 2200);
}
