// MOD: la selezione usa gli ID MovieLens, mai il titolo come identificatore.
const labels = JSON.parse(document.querySelector('#selection-labels').textContent);
const app = document.querySelector('#movie-app');
const minMovies = Number(app.dataset.min);
const maxMovies = Number(app.dataset.max);
const selected = new Map();
const draftKey = 'movie-selection-draft';
let movies = JSON.parse(document.querySelector('#retry-movies').textContent);
try {
  const draft = JSON.parse(sessionStorage.getItem(draftKey));
  if (!movies.length && draft?.participation === app.dataset.participation && Array.isArray(draft.movies)) {
    movies = draft.movies.filter(m => Number.isInteger(m?.oldID) && typeof m.title === 'string' && typeof m.genres === 'string');
  }
} catch { /* La selezione resta utilizzabile se lo storage della scheda è disabilitato. */ }
for (const movie of movies.slice(0, maxMovies)) selected.set(movie.oldID, movie);
const results = document.querySelector('#results');
const search = document.querySelector('#search');
let lastResults = [];
let sequence = 0;
let timer;
let sampleMovies = JSON.parse(document.querySelector('#sample-movies').textContent);
const posterUrls = JSON.parse(document.querySelector('#poster-urls').textContent);

function movieRow(movie, action, adding) {
  const label = labels[adding ? "Aggiungi" : "Rimuovi"];
  const row = document.createElement('div'); row.className = 'movie-row';
  const poster = document.querySelector('#poster-template').content.firstElementChild.cloneNode(true);
  const imageUrl = movie.poster_url || posterUrls[movie.oldID];
  if (imageUrl) { const image = poster.querySelector('img'); image.src = imageUrl; image.hidden = false; }
  const info = document.createElement('div'); info.className = 'movie-info';
  const title = document.createElement('strong'); title.textContent = movie.title;
  const genres = document.createElement('small'); genres.textContent = movie.genres.replaceAll('|', ' · ');
  const button = document.createElement('button'); button.type = 'button'; button.className = 'icon-button';
  button.textContent = adding ? '+' : '×'; button.setAttribute('aria-label', `${label} ${movie.title}`);
  button.disabled = adding && (selected.has(movie.oldID) || selected.size >= maxMovies);
  button.addEventListener('click', () => { action(movie); render(); });
  info.append(title, genres); row.append(poster, info, button); return row;
}
function render() {
  try {
    sessionStorage.setItem(draftKey, JSON.stringify({participation: app.dataset.participation, movies: [...selected.values()]}));
  } catch { /* Storage non disponibile. */ }
  document.querySelector('#samples').replaceChildren(...sampleMovies.map(movie => movieRow(movie, m => selected.set(m.oldID, m), true)));
  results.replaceChildren(...lastResults.map(movie => movieRow(movie, m => selected.set(m.oldID, m), true)));
  const box = document.querySelector('#selected'); box.replaceChildren();
  if (!selected.size) { const empty = document.createElement('p'); empty.className = 'empty'; empty.textContent = labels["I film che scegli appariranno qui."]; box.append(empty); }
  for (const movie of selected.values()) box.append(movieRow(movie, m => selected.delete(m.oldID), false));
  document.querySelector('#counter').textContent = `${selected.size} ${labels["scelti"]}`;
  document.querySelector('#submit').disabled = selected.size < minMovies || selected.size > maxMovies;
  const inputs = document.querySelector('#selected-inputs'); inputs.replaceChildren();
  for (const id of selected.keys()) { const input = document.createElement('input'); input.type = 'hidden'; input.name = 'movie_id'; input.value = id; inputs.append(input); }
}
search.addEventListener('input', () => {
  clearTimeout(timer); const current = ++sequence; const query = search.value.trim();
  if (!query) { lastResults = []; document.querySelector('#search-status').textContent = ''; render(); return; }
  timer = setTimeout(async () => {
    try {
      const response = await fetch(`${app.dataset.searchUrl}?q=${encodeURIComponent(query)}`);
      if (!response.ok) throw new Error('Ricerca non disponibile');
      const movies = await response.json(); if (current !== sequence) return;
      lastResults = movies; document.querySelector('#search-status').textContent = `${movies.length} ${labels["risultati"]}`; render();
      if (!movies.length) { const p = document.createElement('p'); p.className = 'empty'; p.textContent = labels["Nessun film trovato."]; results.append(p); }
    } catch (_) { if (current !== sequence) return; lastResults = []; render(); const p = document.createElement('p'); p.className = 'notice'; p.textContent = labels["Ricerca non disponibile. Riprova."]; results.append(p); }
  }, 200);
});
document.querySelector('#more-movies').addEventListener('click', async event => {
  const button = event.currentTarget; button.disabled = true;
  let exhausted = false;
  const status = document.querySelector('#sample-status'); status.textContent = '';
  try {
    const response = await fetch(app.dataset.sampleUrl, {method: 'POST'});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || labels["Proposte non disponibili. Riprova."]);
    document.querySelector('#selection-revision').value = response.headers.get('X-Participation-Revision');
    if (!data.length) {
      exhausted = true; status.textContent = labels["Hai visto tutte le proposte. Puoi continuare con la ricerca."];
    } else { sampleMovies = data; render(); }
  } catch (error) { status.textContent = error.message; }
  finally { button.disabled = exhausted; }
});
render();
