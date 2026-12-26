import test from 'node:test';
import assert from 'node:assert/strict';

class Element {
  children = [];
  dataset = {};
  classList = { toggle() {} };
  value = '';
  textContent = '';
  hidden = false;
  disabled = false;
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  focus() {}
  scrollIntoView() {}
}

test('workflow state filters, resumed tasks and stale logs stay isolated', async () => {
  const elements = new Map();
  const get = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const filters = ['', 'deployed', 'other'].map(filter => Object.assign(new Element(), { dataset: { filter } }));
  globalThis.document = {
    getElementById: get,
    createElement: () => new Element(),
    querySelectorAll: () => filters,
  };
  globalThis.Option = class { constructor(text, value) { this.text = text; this.value = value; } };
  let finishTask, finishLog, confirmations = 0;
  globalThis.confirm = () => { confirmations++; return false; };
  const tasks = new Promise(resolve => { finishTask = resolve; });
  const logs = new Promise(resolve => { finishLog = resolve; });
  const workflows = [{ id: 'comfyui-a', app: 'a', gpu: 'L40S' }, { id: 'comfyui-b', app: 'b', gpu: 'A100' }];
  const calls = [];
  globalThis.fetch = async path => {
    calls.push(path);
    let data;
    if (path === '/api/workflows') data = workflows;
    else if (path === '/api/status') data = { apps: { a: { state: 'deployed' } }, links: {} };
    else if (path === '/api/tasks') data = { 'comfyui-b': { action: 'stop', id: 'running-stop', state: 'running' } };
    else if (path === '/api/task/running-stop') data = await tasks;
    else if (path.startsWith('/api/logs?')) data = await logs;
    else throw Error('Unexpected: ' + path);
    return { ok: true, json: async () => data };
  };
  const { init, load, refresh } = await import('../frontend/js/workflows.js');
  const pages = [];
  init(() => {}, page => pages.push(page));
  await load();
  assert.equal(get('count-all').textContent, 2);
  filters[2].onclick();
  assert.equal(get('wf-count').textContent, '0 / 2 个工作流');
  filters[0].onclick();
  get('workflow-list').children[0].onclick();
  assert.equal(get('detail-id').textContent, 'comfyui-a');
  await refresh();
  assert.equal(confirmations, 0, 'already-running stop must not prompt again');
  assert.equal(get('detail-id').textContent, 'comfyui-a');
  assert.equal(get('count-deployed').textContent, 1);
  assert.equal(get('count-other').textContent, 1);
  assert(calls.includes('/api/task/running-stop'));
  assert.equal(get('deploy').disabled, false, 'other workflow cannot disable current detail');
  const pendingLog = get('logs-btn').onclick();
  get('workflow-list').children[1].onclick();
  assert.equal(get('detail-id').textContent, 'comfyui-b');
  assert.equal(get('deploy').disabled, true);
  finishLog({ log: 'old log for a' });
  await pendingLog;
  assert.notEqual(get('log-text').textContent, 'old log for a');
  finishTask({ state: 'success', log: 'done' });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(get('deploy').disabled, false);
  filters[2].onclick();
  assert.equal(get('wf-count').textContent, '1 / 2 个工作流');
  get('reset').onclick();
  assert.equal(get('wf-count').textContent, '2 / 2 个工作流');
  get('asset-workflow').value = 'comfyui-b';
  await load();
  assert.equal(get('asset-workflow').value, 'comfyui-b');
  assert(pages.every(page => page === 'workflows'));
});
