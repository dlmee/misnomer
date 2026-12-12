/**
 * Misnomer annotation Sheet: a web app that lets pipeline/sheet_sync.py write and read annotator tabs.
 *
 * Setup (once, in the annotation spreadsheet):
 *   1. Extensions > Apps Script; replace the editor's contents with this file; save.
 *   2. Project Settings (gear) > Script Properties > add SECRET = a long random string
 *      (e.g. python3 -c "import secrets; print(secrets.token_urlsafe(32))").
 *   3. Deploy > New deployment > type Web app; Execute as: Me; Who has access: Anyone; Deploy; authorise.
 *      Copy the web app URL (ends in /exec).
 *   4. In your shell: export MISNOMER_SHEET_URL=<url> MISNOMER_SHEET_SECRET=<secret> (keep both out of git).
 * After editing this file: Deploy > Manage deployments > edit > Version: New version (the URL stays the same).
 *
 * Requests are POSTed JSON: {secret, action, tab, ...}. Replies are JSON: {ok: true, ...} or {ok: false, error}.
 *   push    {tab, rows, layout, force}  create or replace the tab with rows (first row = header) and lay it out.
 *           Refuses when the tab already has labels in layout.labelCols, unless force.
 *   pull    {tab}                       returns {rows}: the tab's displayed values, header first.
 *   append  {tab, rows}                 adds rows (no header) under the last filled row.
 * Everything is written as plain text ("@" format), so replies starting with "=" or "-" stay text.
 */

function doPost(e) {
  try {
    var req = JSON.parse(e.postData.contents);
    var secret = PropertiesService.getScriptProperties().getProperty('SECRET');
    if (!secret || req.secret !== secret) return reply({ok: false, error: 'bad secret'});
    var lock = LockService.getDocumentLock();
    lock.waitLock(30000);
    try {
      var ss = SpreadsheetApp.getActiveSpreadsheet();
      if (req.action === 'push') return reply(push(ss, req));
      if (req.action === 'pull') return reply(pull(ss, req));
      if (req.action === 'append') return reply(append(ss, req));
      return reply({ok: false, error: 'unknown action ' + req.action});
    } finally {
      lock.releaseLock();
    }
  } catch (err) {
    return reply({ok: false, error: String(err && err.stack || err)});
  }
}

function reply(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}

function labelCount(sh, header, labelCols) {
  var last = sh.getLastRow();
  if (last < 2) return 0;
  var have = sh.getRange(1, 1, 1, sh.getLastColumn()).getDisplayValues()[0];
  var n = 0;
  labelCols.forEach(function (c) {
    var j = have.indexOf(c);
    if (j < 0) return;
    sh.getRange(2, j + 1, last - 1, 1).getDisplayValues().forEach(function (r) {
      var v = String(r[0]).trim().toLowerCase();
      if (v && v !== 'false' && v !== 'no') n++;
    });
  });
  return n;
}

function push(ss, req) {
  var rows = req.rows, L = req.layout || {}, header = rows[0];
  var nr = rows.length, nc = header.length;
  var sh = ss.getSheetByName(req.tab);
  if (sh) {
    var n = labelCount(sh, header, L.labelCols || []);
    if (n && !req.force) return {ok: false, error: req.tab + ' already has ' + n + ' label cells; pass force to replace'};
    sh.clear();
    sh.getDataRange().clearDataValidations();
  } else {
    sh = ss.insertSheet(req.tab, ss.getNumSheets());
  }
  // size the grid to the data
  if (sh.getMaxRows() < nr) sh.insertRowsAfter(sh.getMaxRows(), nr - sh.getMaxRows());
  if (sh.getMaxRows() > nr + 1) sh.deleteRows(nr + 2, sh.getMaxRows() - nr - 1);
  if (sh.getMaxColumns() < nc) sh.insertColumnsAfter(sh.getMaxColumns(), nc - sh.getMaxColumns());
  if (sh.getMaxColumns() > nc) sh.deleteColumns(nc + 1, sh.getMaxColumns() - nc);

  var all = sh.getRange(1, 1, nr, nc);
  all.setNumberFormat('@').setValues(rows);
  all.setWrap(true).setVerticalAlignment('top').setFontSize(10);
  sh.getRange(1, 1, 1, nc).setFontWeight('bold').setBackground('#e6e6eb');
  sh.setFrozenRows(1);
  sh.setFrozenColumns(L.frozenCols || 0);

  var col = function (name) { return header.indexOf(name) + 1; };
  var body = function (name) { return sh.getRange(2, col(name), Math.max(nr - 1, 1), 1); };
  var hex = function (c) {
    return '#' + c.map(function (x) { return ('0' + Math.round(x * 255).toString(16)).slice(-2); }).join('');
  };
  header.forEach(function (name, j) {
    sh.setColumnWidth(j + 1, (L.widths || {})[name] || 85);
  });
  (L.bands || []).forEach(function (b) {
    var a = col(b[0]), z = col(b[1]);
    if (a > 0 && z >= a) sh.getRange(2, a, Math.max(nr - 1, 1), z - a + 1).setBackground(hex(b[2]));
  });
  (L.checks || []).forEach(function (name) {
    if (col(name) > 0) body(name).setDataValidation(
      SpreadsheetApp.newDataValidation().requireCheckbox('yes', 'no').setAllowInvalid(true).build());
  });
  Object.keys(L.choices || {}).forEach(function (name) {
    if (col(name) > 0) body(name).setDataValidation(
      SpreadsheetApp.newDataValidation().requireValueInList(L.choices[name], true).setAllowInvalid(true).build());
  });
  (L.clip || []).forEach(function (name) {
    if (col(name) > 0) body(name).setWrapStrategy(SpreadsheetApp.WrapStrategy.CLIP).setFontSize(9);
  });
  (L.big || []).forEach(function (name) { if (col(name) > 0) body(name).setFontSize(11); });
  (L.hidden || []).forEach(function (name) { if (col(name) > 0) sh.hideColumns(col(name)); });
  return {ok: true, tab: req.tab, rows: nr - 1, cols: nc};
}

function pull(ss, req) {
  var sh = ss.getSheetByName(req.tab);
  if (!sh) return {ok: false, error: 'no tab ' + req.tab};
  return {ok: true, rows: sh.getDataRange().getDisplayValues()};
}

function append(ss, req) {
  var sh = ss.getSheetByName(req.tab);
  if (!sh) return {ok: false, error: 'no tab ' + req.tab};
  var rows = req.rows;
  if (!rows.length) return {ok: true, added: 0};
  var start = sh.getLastRow() + 1;
  var need = start + rows.length - 1 - sh.getMaxRows();
  if (need > 0) sh.insertRowsAfter(sh.getMaxRows(), need);
  // new rows copy the formatting and validation of the last data row
  if (start > 2) sh.getRange(start - 1, 1, 1, sh.getLastColumn())
    .copyTo(sh.getRange(start, 1, rows.length, sh.getLastColumn()), SpreadsheetApp.CopyPasteType.PASTE_FORMAT, false);
  if (start > 2) sh.getRange(start - 1, 1, 1, sh.getLastColumn())
    .copyTo(sh.getRange(start, 1, rows.length, sh.getLastColumn()), SpreadsheetApp.CopyPasteType.PASTE_DATA_VALIDATION, false);
  sh.getRange(start, 1, rows.length, rows[0].length).setNumberFormat('@').setValues(rows);
  return {ok: true, added: rows.length};
}
