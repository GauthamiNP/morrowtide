const $ = (id) => document.getElementById(id), day = (s) => new Date(s + 'T00:00:00Z');
const num = (v) => d3.format(v >= 100 || Number.isInteger(v) ? ',.0f' : ',.1f')(v);
const short = d3.utcFormat('%-d %b'), long = d3.utcFormat('%-d %B %Y'), withDay = d3.utcFormat('%a %-d %b %Y');
const MODELS = {average: 'Average of the three', arima: 'ARIMA', prophet: 'Prophet', lstm: 'LSTM',
  'weekday-average': '4-week weekday average', 'last-week': 'Last week repeated'};
const slug = (name) => Object.keys(MODELS).find((k) => MODELS[k] === name);
let datasets = [], data = null, sales = [], run = null, scores = [], check = [], horizon = 30, online = false;

async function api(path, options) {
  const r = await fetch('/api/' + path, options);
  const body = r.status === 204 ? null : await r.json().catch(() => null);
  if (!r.ok) throw new Error(typeof body?.detail === 'string' ? body.detail : 'Something in that request is not valid, or the server failed.');
  return body;
}
const post = (path, body) => api(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
function note(id, text, bad = false) { $(id).textContent = text; $(id).classList.toggle('bad', bad); }
/** Run fn and show what went wrong, if anything, in the given note. */
const guard = (id, fn) => async (e) => { try { await fn(e); } catch (err) { note(id, err.message, true); } };

function chart(el, rows, height, label, peak) {
  el.replaceChildren();
  if (!rows.length) return;
  const w = el.clientWidth, m = {t: 12, r: 14, b: 26, l: 44};
  const x = d3.scaleUtc(d3.extent(rows, (r) => day(r.date)), [m.l, w - m.r]);
  const y = d3.scaleLinear([0, d3.max(rows, (r) => Math.max(r.actual ?? 0, r.forecast ?? 0, r.high ?? 0)) || 1], [height - m.b, m.t]).nice(5);
  const svg = d3.select(el).append('svg').attr('viewBox', `0 0 ${w} ${height}`).attr('height', height).attr('role', 'img').attr('aria-label', label);
  for (const v of y.ticks(5)) {
    svg.append('line').attr('x1', m.l).attr('x2', w - m.r).attr('y1', y(v)).attr('y2', y(v)).style('stroke', 'var(--line)');
    svg.append('text').attr('x', m.l - 6).attr('y', y(v) + 4).attr('text-anchor', 'end').text(d3.format('~s')(v));
  }
  const years = rows.length > 400;
  for (const t of x.ticks(Math.max(2, Math.floor(w / 110)))) svg.append('text').attr('x', x(t)).attr('y', height - 6).attr('text-anchor', x(t) > w - 40 ? 'end' : 'middle').text(years ? d3.utcFormat('%b %Y')(t) : short(t));
  const band = rows.filter((r) => r.low != null), px = (r) => x(day(r.date));
  if (band.length) svg.append('path').attr('d', d3.area().x(px).y0((r) => y(r.low)).y1((r) => y(r.high))(band)).style('fill', 'var(--teal)').style('opacity', .25);
  for (const [f, color, width] of [['actual', 'var(--ink)', 2], ['forecast', 'var(--teal)', 3]])
    svg.append('path').attr('d', d3.line().x(px).y((r) => y(r[f]))(rows.filter((r) => r[f] != null))).style('fill', 'none').style('stroke', color).style('stroke-width', years ? 1 : width).style('stroke-linejoin', 'round');
  if (peak) svg.append('circle').attr('cx', px(peak)).attr('cy', y(peak.forecast)).attr('r', 5).style('fill', 'var(--amber)').style('stroke', 'var(--card)').style('stroke-width', 2);
  const rule = svg.append('line').attr('y1', m.t).attr('y2', height - m.b).style('stroke', 'var(--edge)').style('display', 'none');
  const tip = d3.select(el).append('div').attr('class', 'tip').style('display', 'none');
  svg.on('pointermove pointerdown', (e) => {
    const t = x.invert(d3.pointer(e)[0]), r = rows[d3.minIndex(rows, (q) => Math.abs(day(q.date) - t))], at = px(r);
    tip.text([withDay(day(r.date)), r.actual != null && num(r.actual) + ' actual', r.forecast != null && num(r.forecast) + ' forecast', r.low != null && `${num(r.low)} to ${num(r.high)} range`].filter(Boolean).join('\n')).style('display', null);
    const tw = tip.node().offsetWidth;
    tip.style('left', Math.max(0, at + 12 + tw > w ? at - tw - 12 : at + 12) + 'px');
    rule.attr('x1', at).attr('x2', at).style('display', null);
  }).on('pointerleave', () => { tip.style('display', 'none'); rule.style('display', 'none'); });
}

const shown = () => (run ? run.days.slice(0, horizon) : []);
const busiest = (days) => days.reduce((a, r) => (r.forecast > a.forecast ? r : a));

function draw() {
  const ahead = shown(), days = new Map(sales.map((s) => [s.date, {date: s.date, actual: s.units}]));
  for (const d of ahead) days.set(d.date, {...days.get(d.date), ...d});
  chart($('main'), [...days.values()].sort((a, b) => d3.ascending(a.date, b.date)), 340, 'Line chart of past daily sales and the forecast with its 80% range', ahead.length ? busiest(ahead) : null);
  chart($('check'), check, 240, 'Line chart of actual sales and the forecast in the latest 30-day test');
}

function show() {
  const d = shown(), has = d.length > 0;
  for (const id of ['figs', 'tests', 'runbox', 'daysbox']) $(id).hidden = !has;
  $('nodays').hidden = has;
  $('remove').hidden = data.id === 1;
  for (const b of $('horizon').children) {
    b.disabled = !has || (run.days.length < +b.dataset.days && b.dataset.days !== '7');
    b.setAttribute('aria-pressed', String(has && +b.dataset.days === horizon));
  }
  $('download').setAttribute('aria-disabled', String(!has));
  if (has) $('download').href = `/api/forecasts/${run.id}/csv?days=${horizon}`; else $('download').removeAttribute('href');
  if (!has) {
    $('title').textContent = 'Ready for its first forecast';
    $('intro').textContent = `${data.name}: ${num(data.days)} days of sales, up to ${long(day(data.last_day))}. Pick a model and press Run forecast.`;
    return draw();
  }
  const total = d3.sum(d, (r) => r.forecast), top = busiest(d), n = d.length === 1 ? 'one day' : d.length + ' days';
  $('title').textContent = `About ${num(+d3.format('.3~r')(total))} units expected in ${n}`;
  $('intro').textContent = `${data.name}, ${long(day(d[0].date))} to ${long(day(d.at(-1).date))}. Model: ${run.model}, using sales up to ${long(day(run.sales_through))}.`;
  $('total').textContent = num(total); $('totaltext').textContent = 'units in ' + n;
  $('mean').textContent = num(total / d.length);
  $('peak').textContent = num(top.forecast);
  $('peakday').textContent = 'units on the busiest day, ' + d3.utcFormat('%A %-d %B')(day(top.date));
  const s = scores.find((r) => r.period === 'check' && r.model === run.model);
  $('miss').textContent = s ? s.wape_percent.toFixed(1) + '%' : 'Not tested';
  $('misstext').textContent = s ? `daily miss in the latest 30-day test; its total came out ${Math.abs(s.bias_percent).toFixed(1)}% too ${s.bias_percent < 0 ? 'low' : 'high'}` : '';
  $('rows').replaceChildren(...d.map((r) => {
    const tr = document.createElement('tr');
    for (const t of [withDay(day(r.date)), num(r.forecast), num(r.low), num(r.high)]) tr.insertCell().textContent = t;
    return tr;
  }));
  const b = scores.filter((r) => r.period === 'backtest'), max = d3.max(b, (r) => r.wape_percent) || 1;
  $('scoretext').textContent = `Total miss as a share of sales, over ${b[0]?.months ?? 0} past 30-day tests. Lower is better.`;
  $('scores').replaceChildren(...b.map((r) => {
    const row = document.createElement('div'), name = document.createElement('div'), cell = document.createElement('span'), bar = document.createElement('i');
    row.className = r.model === run.model ? 'row on' : 'row'; name.textContent = r.model; bar.style.width = 68 * r.wape_percent / max + '%';
    cell.append(bar, r.wape_percent.toFixed(1) + '%'); row.append(name, cell); return row;
  }));
  if (check.length) $('checktext').textContent = `${run.model}, ${long(day(check[0].date))} to ${long(day(check.at(-1).date))}, forecast from earlier sales only.`;
  draw();
}

async function loadSales() {
  sales = await api(`sales?dataset=${data.id}&days=${$('range').value}`);
  $('date').value = d3.utcFormat('%Y-%m-%d')(d3.utcDay.offset(day(data.last_day), 1));
}
async function openRun(id) {
  run = await api('forecasts/' + id);
  if (run.days.length < horizon) horizon = [30, 14, 7].find((n) => n <= run.days.length) ?? 7;
  check = await api(`check?dataset=${data.id}&model=${slug(run.model)}`);
}
async function loadRuns() {
  const runs = await api('forecasts?dataset=' + data.id);
  scores = await api('scores?dataset=' + data.id);
  $('run').replaceChildren(...runs.map((r) => new Option(`#${r.id}: ${r.model}, from ${short(day(r.first_day))}`, r.id)));
  run = null; check = [];
  if (runs.length) await openRun(runs[0].id);
}
async function openDataset(id) {
  datasets = await api('datasets');
  data = datasets.find((d) => d.id === id) ?? datasets[0];
  $('dataset').replaceChildren(...datasets.map((d) => new Option(d.name, d.id)));
  $('dataset').value = data.id;
  horizon = 30; note('makenote', ''); note('addnote', '');
  await Promise.all([loadSales(), loadRuns()]);
  show();
}

$('dataset').onchange = guard('makenote', (e) => openDataset(+e.target.value));
$('range').onchange = guard('makenote', async () => { await loadSales(); draw(); });
$('run').onchange = guard('makenote', async (e) => { await openRun(e.target.value); show(); });
$('horizon').onclick = (e) => { if (e.target.dataset.days) { horizon = +e.target.dataset.days; show(); } };
$('make').onclick = async () => {
  const on = data.id, model = $('model').value, busy = ['make', 'dataset', 'open', 'remove'], start = Date.now();
  let step = '';
  busy.forEach((id) => { $(id).disabled = true; });
  const say = () => note('makenote', `${step} This can take a few minutes. (${Math.round((Date.now() - start) / 1000)} s)`);
  const timer = setInterval(say, 1000);
  try {
    if (!scores.some((s) => s.model === MODELS[model])) {
      step = 'First forecast with this model: testing it on past months of your sales.'; say();
      await post('tests', {dataset: on, model});
    }
    step = 'Fitting the model and forecasting.'; say();
    const r = await post('forecasts', {dataset: on, model});
    horizon = 30; await loadRuns(); show();
    note('makenote', `Done. Forecast #${r.id} is saved.`);
  } catch (err) { note('makenote', err.message, true); }
  clearInterval(timer); busy.forEach((id) => { $(id).disabled = false; });
};
$('add').onsubmit = guard('addnote', async (e) => {
  e.preventDefault();
  const d = $('date').value;
  data = await post('sales?dataset=' + data.id, [{date: d, units: +$('units').value}]);
  await loadSales(); draw(); $('units').value = '';
  note('addnote', `Saved ${long(day(d))}. Run a new forecast to use it.`);
});
$('remove').onclick = guard('addnote', async () => {
  if (!confirm(`Delete "${data.name}" and its forecasts?`)) return;
  await api('datasets/' + data.id, {method: 'DELETE'});
  await openDataset(1);
});

$('open').onclick = () => { note('uploadnote', ''); $('dialog').showModal(); };
$('cancel').onclick = () => $('dialog').close();
$('file').onchange = () => { if (!$('name').value && $('file').files[0]) $('name').value = $('file').files[0].name.replace(/\.\w+$/, ''); };
$('upload').onsubmit = async (e) => {
  e.preventDefault(); $('send').disabled = true; note('uploadnote', 'Reading the file.');
  try {
    const d = await api('datasets?' + new URLSearchParams({name: $('name').value, us: $('us').checked}),
      {method: 'POST', headers: {'Content-Type': 'text/csv'}, body: $('file').files[0]});
    await openDataset(d.id); $('dialog').close(); $('upload').reset();
    note('makenote', [online ? 'Only you can see these sales, and they are deleted when this free server restarts.' : 'Your sales are stored on this computer.', ...d.notes].join(' '));
  } catch (err) { note('uploadnote', err.message, true); }
  $('send').disabled = false;
};
/** On the web, offer only the models the server can run, and say what happens to people's data. */
async function start() {
  online = (await api('health')).online;
  if (online) {
    for (const o of [...$('model').options]) if (o.value !== 'prophet') o.remove();
    $('where').textContent = 'Only you can see it. It is deleted when this free server restarts, which can be after 15 quiet minutes, so download what you want to keep.';
    $('onlinenote').hidden = false;
  }
  await openDataset(1);
}
start().then(() => new ResizeObserver(draw).observe($('main')))
  .catch((err) => { $('title').textContent = 'The dashboard could not load its data'; $('intro').textContent = err.message; });
