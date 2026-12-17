// Pluto photo list and home/personal tab switching.
const PLUTO = [
  ['first_day',            'First day in the house (9/17/2020)'],
  ['blanket',              'Laying down with his lucky blanket'],
  ['panther',              'The vicious panther stalks his unfortunate prey'],
  ['under_table',          'Hiding from his first thunderstorm'],
  ['first_sofa',           'Staging a hostile takeover of his first sofa'],
  ['business_negotiation', 'After making a shrewd business deal'],
  ['doghouse',             'Reclining in the doghouse, which he would later repurpose as a launchpad for unreachable towels'],
  ['wistful_stare',        'Staring wistfully at the pool'],
  ['second_sofa',          "As if one sofa wasn't enough, now there's two of them"],
  ['demanding',            'Trying to make us feel guilty for not giving him our food earlier'],
  ['contemplation',        'Setting his mind to the Herculean task of whether he should go downstairs or not'],
  ['side_eye',             'Pretending he did nothing wrong'],
  ['sofa',                 "Of course, you can't just take over all the sofas in one house, you must do so in another too"],
  ['after_pool',           'Refusing to stop swimming'],
  ['bed',                  'Why stop at sofas when beds are there for the taking'],
  ['refusing_dry',         'Refusing to be dried post-swim'],
  ['graduated',            'Graduated, in 20× less time than it took me', '.jpeg'],
  ['me_and_pluto',         'Pictured: a handsome young lad with a bright future. Also pictured: me.', '.jpeg']
];

// One photo at a time, in order, since the captions read as a story.
// Previous/Next buttons, a click on the photo, arrow keys, or a swipe move through it.
function setupPluto() {
  const img = document.getElementById('pluto-img');
  const frame = document.getElementById('pluto-frame');
  const caption = document.getElementById('pluto-caption');
  const count = document.getElementById('pluto-count');
  const prev = document.getElementById('pluto-prev');
  const next = document.getElementById('pluto-next');
  const src = i => 'img/pluto/' + PLUTO[i][0] + (PLUTO[i][2] || '.jpg');
  let i = 0;

  function show(n) {
    i = Math.max(0, Math.min(PLUTO.length - 1, n));
    img.src = src(i);
    img.alt = caption.textContent = PLUTO[i][1];
    count.textContent = (i + 1) + ' / ' + PLUTO.length;
    prev.disabled = i === 0;
    next.textContent = i === PLUTO.length - 1 ? 'Start over' : 'Next →';
    [i - 1, i + 1].forEach(j => { if (j >= 0 && j < PLUTO.length) new Image().src = src(j); });
  }
  const forward = () => show(i === PLUTO.length - 1 ? 0 : i + 1);

  prev.addEventListener('click', () => show(i - 1));
  next.addEventListener('click', forward);

  // tap or click the photo: right two thirds go forward, left third goes back
  let startX = null;
  frame.addEventListener('pointerdown', e => { startX = e.clientX; });
  frame.addEventListener('pointerup', e => {
    if (startX == null) return;
    const dx = e.clientX - startX;
    startX = null;
    if (Math.abs(dx) > 40) { dx < 0 ? forward() : show(i - 1); return; }
    const r = frame.getBoundingClientRect();
    e.clientX - r.left < r.width / 3 ? show(i - 1) : forward();
  });

  document.addEventListener('keydown', e => {
    if (document.getElementById('personal').hidden || e.altKey || e.metaKey || e.ctrlKey) return;
    if (e.key === 'ArrowRight') forward();
    else if (e.key === 'ArrowLeft') show(i - 1);
  });

  show(0);
}

function setupTabs() {
  const home = document.getElementById('home');
  const personal = document.getElementById('personal');
  function show() {
    const id = location.hash.slice(1);
    const onPersonal = id === 'personal' || (id && personal.querySelector('#' + CSS.escape(id)));
    home.hidden = !!onPersonal;
    personal.hidden = !onPersonal;
    document.querySelectorAll('[data-tab]').forEach(a =>
      a.toggleAttribute('aria-current', (a.dataset.tab === 'personal') === !!onPersonal));
    const target = id && id !== 'personal' && id !== 'home' && document.getElementById(id);
    if (target) target.scrollIntoView();
    else window.scrollTo(0, 0);
  }
  window.addEventListener('hashchange', show);
  show();
}
