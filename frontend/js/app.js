import { init as initWorkflows, load as loadWorkflows, refresh } from './workflows.js';
import { init as initAssets, load as loadAssets, close } from './assets.js';

const pages = { overview: '总览', workflows: '工作流', assets: '资产库' };
const notice = document.getElementById('notice');
const refreshButton = document.getElementById('refresh');
const nav = document.querySelectorAll('.nav');
let current, timeout, assetLoaded = false, workflowsLoaded = false;

function notify(message) {
  notice.textContent = message;
  notice.hidden = false;
  clearTimeout(timeout);
  timeout = setTimeout(() => notice.hidden = true, 6000);
}

function navigate(page) {
  if (!Object.hasOwn(pages, page)) return;
  if (current === 'assets' && page !== current) close();
  if (current !== page) window.scrollTo(0, 0);
  current = page;
  for (const key of Object.keys(pages)) document.getElementById(key).hidden = key !== page;
  for (const button of nav) {
    const active = button.dataset.page === page;
    button.classList.toggle('active', active);
    button.setAttribute('aria-current', active ? 'page' : 'false');
  }
  document.getElementById('page-title').textContent = pages[page];
  document.getElementById('breadcrumb').textContent = 'Workspace / ' + pages[page];
  if (page === 'assets' && !assetLoaded) {
    assetLoaded = true;
    loadAssets();
  }
}

async function sync() {
  if (refreshButton.disabled) return;
  refreshButton.disabled = true;
  refreshButton.lastChild.textContent = ' 同步中…';
  try {
    await loadWorkflows();
    workflowsLoaded = true;
    if (current === 'assets') await loadAssets();
    await refresh();
    refreshButton.title = '上次同步 ' + new Date().toLocaleTimeString();
  } catch (error) {
    const message = workflowsLoaded ? '工作流同步失败' : '工作流加载失败';
    const empty = document.querySelector('#featured .empty');
    if (empty) empty.textContent = message + '，请点击刷新重试。';
    notify(message + '：' + error.message);
  } finally {
    refreshButton.disabled = false;
    refreshButton.lastChild.textContent = ' 刷新';
  }
}

for (const button of nav) button.onclick = () => navigate(button.dataset.page);
initWorkflows(notify, navigate);
initAssets(notify);
refreshButton.onclick = sync;
navigate('overview');
sync();
