// Test de la logique de présentation avec un DOM minimal, sans navigateur.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const html = fs.readFileSync(path.join(__dirname, '14_Demo_Sans_Widgets.html'), 'utf8');
const payloadText = html.match(/<script id="demo-data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const script = html.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
const data = JSON.parse(payloadText);
const elements = {};
class Element {
  constructor() { this.options = []; this.value = ''; this.innerHTML = ''; this.events = {}; }
  add(option) { this.options.push(option); if (this.options.length === 1) this.value = option.value; }
  addEventListener(name, callback) { this.events[name] = callback; }
}
for (const id of ['model', 'profile', 'prediction', 'metrics', 'features', 'demo-data']) elements[id] = new Element();
elements['demo-data'].textContent = payloadText;
const context = vm.createContext({document: {getElementById: id => elements[id]}, Option: function(text, value) { this.text = text; this.value = value; }});
vm.runInContext(script, context);
assert.equal(elements.model.options.length, 13);
assert.equal(elements.profile.options.length, 3);
let checks = 0;
for (const profile of Object.keys(data.profiles)) {
  elements.profile.value = profile;
  elements.profile.events.change();
  for (const model of Object.keys(data.models)) {
    elements.model.value = model;
    elements.model.events.change();
    assert.ok(elements.prediction.innerHTML.includes(model));
    for (const label of ['TPR','FPR','F1-Score','Précision','Recall']) assert.ok(elements.metrics.innerHTML.includes(label));
    assert.equal((elements.metrics.innerHTML.match(/<tr/g) || []).length, 2);
    const expectedF1 = data.models[model].metrics['F1-Score'].toFixed(3).replace('.', ',');
    assert.ok(elements.metrics.innerHTML.includes(expectedF1));
    checks++;
  }
  elements.model.value = '__tous__';
  elements.model.events.change();
  assert.equal((elements.metrics.innerHTML.match(/<tr/g) || []).length, 13);
  for (const model of Object.keys(data.models)) assert.ok(elements.prediction.innerHTML.includes(model));
  checks++;
}
const report = {status: 'passed', modelSelections: 36, allModelComparisons: 3, checks, externalScripts: 0, browserVisualInspection: false};
fs.writeFileSync(path.join(__dirname, 'verification_demo14_html.json'), JSON.stringify(report, null, 2));
console.log(JSON.stringify(report));
