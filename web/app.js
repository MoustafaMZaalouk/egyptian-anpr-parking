const fmt = n => new Intl.NumberFormat('en-US').format(n);
const dur = m => { m = Math.round(m||0); return m >= 60 ? `${Math.floor(m/60)} س ${m%60} د` : `${m} د`; };
const detail = e => { try { return typeof e.detail === 'string' ? JSON.parse(e.detail || '{}') : (e.detail || {}); } catch { return {}; } };
const KIND = {entry:['دخول','entry'], exit:['خروج','exit'], plate_confirmed:['قراءة لوحة','read'],
              entered_zone:['دخل المنطقة','read'], left_zone:['خرج من المنطقة','read']};

async function tick(){
  try{
    const r = await fetch('api/state', {cache:'no-store'});
    const s = await r.json();
    document.getElementById('clock').textContent = s.now.split(' ')[1];
    document.getElementById('date').textContent = s.now.split(' ')[0];
    document.getElementById('kpi-inside').textContent = fmt(s.summary.inside);
    document.getElementById('kpi-exits').textContent = fmt(s.summary.exits_today);
    document.getElementById('kpi-revenue').textContent = fmt(s.summary.revenue_today);
    document.getElementById('kpi-reads').textContent = fmt(s.summary.plate_reads);
    document.getElementById('kpi-currency').textContent = s.tariff.currency === 'EGP' ? 'جنيه' : s.tariff.currency;
    document.getElementById('tariff-tag').textContent =
      `الساعة الأولى ${s.tariff.first_hour} · كل ساعة بعدها ${s.tariff.subsequent_hour} · سماح ${s.tariff.grace_minutes} دقيقة`;

    const body = document.getElementById('inside-body');
    if(!s.inside.length){ body.innerHTML = '<tr><td colspan="7" class="empty">لا توجد سيارات داخل الموقف</td></tr>'; }
    else body.innerHTML = s.inside.map(t => `<tr>
        <td class="plate">${t.plate_arabic||'—'}</td>
        <td class="latin">${t.plate_latin||'—'}</td>
        <td>${t.entry}</td><td>${dur(t.minutes)}</td>
        <td>${t.fee} ${s.tariff.currency}</td><td>${t.confidence}%</td>
        <td class="latin">${t.ticket}</td></tr>`).join('');

    const feed = document.getElementById('feed');
    feed.innerHTML = s.events.map(e => {
      const [label, cls] = KIND[e.kind] || [e.kind, 'read'];
      const time = (e.ts||'').split('T')[1]?.slice(0,8) || '';
      const d = detail(e);
      const extra = e.kind === 'exit' && d.fee != null ? ` · ${d.fee} EGP` : '';
      // Arabic first (the plate as printed), Latin second and smaller
      const ar = d.arabic || e.plate || '';
      const lat = d.arabic && e.plate ? `<span class="latin">${e.plate}</span>` : '';
      return `<li><span class="badge ${cls}">${label}</span>
              <span class="plate">${ar}</span>${lat}<span class="t" dir="ltr">${time}${extra}</span></li>`;
    }).join('') || '<li class="empty">لا أحداث بعد</li>';

    const tb = document.getElementById('tickets-body');
    tb.innerHTML = s.tickets.filter(t=>t.status==='closed').map(t => `<tr>
        <td class="latin">${t.id}</td><td class="plate">${t.plate_arabic||''}</td>
        <td>${(t.exit_ts||'').split('T')[1]?.slice(0,8)||''}</td>
        <td>${dur(t.duration_min)}</td><td>${t.fee} ${s.tariff.currency}</td></tr>`).join('')
      || '<tr><td colspan="5" class="empty">—</td></tr>';

    const img = document.getElementById('frame');
    if(s.frame) img.src = 'frame.jpg?t=' + Date.now();
  }catch(e){ /* server restarting */ }
}
tick(); setInterval(tick, 1500);
