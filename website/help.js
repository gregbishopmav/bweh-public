// Shows the app's own F1 guide (QUICK_START.txt) as a web page, so the site never drifts from the app.
// The release step copies QUICK_START.txt next to this file as quick_start.txt.
(function () {
  const out = document.getElementById('guide');

  function esc(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }
  function inline(s) {
    return esc(s)
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
      .replace(/(^|[^*\w])\*([^*\s][^*]*?)\*(?=[^*\w]|$)/g, '$1<em>$2</em>')
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, '<a href="$2">$1</a>');
  }
  function cells(line) {
    return line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(c => c.trim());
  }

  function render(text) {
    const lines = text.replace(/\r/g, '').split('\n');
    const html = [];
    const toc = [];
    let para = [];
    let listDepth = 0;
    const flushPara = () => { if (para.length) { html.push('<p>' + inline(para.join(' ')) + '</p>'); para = []; } };
    const closeLists = (to) => { while (listDepth > to) { html.push('</li></ul>'); listDepth--; } };

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (/^\s*$/.test(line)) { flushPara(); closeLists(0); continue; }

      let m;
      if ((m = line.match(/^(#{1,3}) (.*)$/))) {
        flushPara(); closeLists(0);
        const level = m[1].length;
        const id = 's' + toc.length;
        if (level === 2) toc.push({ id, title: m[2] });
        html.push(`<h${level}${level === 2 ? ` id="${id}"` : ''}>${inline(m[2])}</h${level}>`);
        continue;
      }
      if (line.trim().startsWith('|')) {
        flushPara(); closeLists(0);
        const rows = [];
        while (i < lines.length && lines[i].trim().startsWith('|')) { rows.push(lines[i]); i++; }
        i--;
        let t = '<div class="table-scroll"><table><thead><tr>' +
          cells(rows[0]).map(c => '<th>' + inline(c) + '</th>').join('') + '</tr></thead><tbody>';
        rows.slice(2).forEach(r => {
          t += '<tr>' + cells(r).map(c => '<td>' + inline(c) + '</td>').join('') + '</tr>';
        });
        html.push(t + '</tbody></table></div>');
        continue;
      }
      if ((m = line.match(/^(\s*)[-*] (.*)$/))) {
        flushPara();
        const depth = Math.floor(m[1].length / 2) + 1;
        if (depth > listDepth) {
          while (listDepth < depth) { html.push('<ul class="plain"><li>'); listDepth++; }
        } else {
          closeLists(depth);
          html.push('</li><li>');
        }
        html.push(inline(m[2]));
        continue;
      }
      if (listDepth) { html.push(' ' + inline(line.trim())); continue; }
      para.push(line.trim());
    }
    flushPara(); closeLists(0);

    // A contents box after the title and intro.
    const tocHtml = '<nav class="toc">' + toc.map(t => `<a href="#${t.id}">${inline(t.title)}</a>`).join('') + '</nav>';
    const firstH2 = html.findIndex(h => h.startsWith('<h2'));
    if (firstH2 > 0) html.splice(firstH2, 0, tocHtml);
    return html.join('\n');
  }

  fetch('quick_start.txt')
    .then(r => { if (!r.ok) throw new Error(r.status); return r.text(); })
    .then(t => { out.innerHTML = render(t); })
    .catch(() => {
      out.innerHTML = '<p>The guide could not be loaded. It also comes with the app: press F1 in any window.</p>';
    });
})();
