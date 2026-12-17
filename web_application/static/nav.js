// Shared top-nav builder, loaded by every page (the shell and every tab's
// own static/index.html) -- the single place the link list and its order
// are decided, so no page can drift out of sync with another, and a new
// tab (including a teammate's, once merged in) shows up everywhere the
// moment it's registered in web_application/tabs/, with no page needing an edit.
(async function () {
  const root = document.getElementById('nav-root');
  if (!root) return;

  let tabs = [];
  try {
    const res = await fetch('/api/tabs');
    const data = await res.json();
    tabs = data.tabs || [];
  } catch (_) {
    root.textContent = 'nav unavailable';
    return;
  }

  const path = location.pathname;
  const links = [{ href: '/', title: 'Overview' }, ...tabs.map(t => ({ href: `/tabs/${t.slug}/`, title: t.title }))];
  root.innerHTML = links.map(l => {
    const active = l.href === '/' ? path === '/' : path.startsWith(l.href);
    return `<a href="${l.href}" class="nav-link${active ? ' active' : ''}">${l.title}</a>`;
  }).join('');
})();
