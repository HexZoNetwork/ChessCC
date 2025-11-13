const knvs = document.getElementById('bgr')
const ctx = knvs.getContext('2d')
let pnts = []
let mouseX = 0
let mouseY = 0
function szup() {
  knvs.width = window.innerWidth
  knvs.height = window.innerHeight
  pnts = []
  const cnt = Math.max(18, Math.floor((knvs.width * knvs.height) / 120000))
  for (let i = 0; i < cnt; i++) {
    pnts.push({ x: Math.random() * knvs.width, y: Math.random() * knvs.height, vx: (Math.random() - 0.5) * 0.35, vy: (Math.random() - 0.5) * 0.35, r: 1.8 + Math.random() * 1.6 })
  }
}
function run() {
  ctx.clearRect(0, 0, knvs.width, knvs.height)
  for (let i = 0; i < pnts.length; i++) {
    const p = pnts[i]
    const ax = (mouseX - knvs.width / 2) * 0.0006
    const ay = (mouseY - knvs.height / 2) * 0.0006
    p.x += p.vx + ax
    p.y += p.vy + ay
    if (p.x < 0 || p.x > knvs.width) p.vx *= -1
    if (p.y < 0 || p.y > knvs.height) p.vy *= -1
    ctx.beginPath()
    ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2)
    ctx.fillStyle = 'rgba(255,255,255,0.06)'
    ctx.fill()
    for (let j = i + 1; j < pnts.length; j++) {
      const q = pnts[j]
      const dx = p.x - q.x
      const dy = p.y - q.y
      const d = Math.sqrt(dx * dx + dy * dy)
      if (d < 160) {
        ctx.strokeStyle = 'rgba(0,198,255,' + (1 - d / 160) * 0.5 + ')'
        ctx.lineWidth = 1
        ctx.beginPath()
        ctx.moveTo(p.x, p.y)
        ctx.lineTo(q.x, q.y)
        ctx.stroke()
      }
    }
  }
  requestAnimationFrame(run)
}
window.addEventListener('resize', szup)
window.addEventListener('mousemove', function(e) { mouseX = e.clientX; mouseY = e.clientY })
szup()
run()
