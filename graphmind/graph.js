// Local workbench only. The knowledge view draws snapshot edges; the event view
// is a separate projection of the user's 5W1H fields, never a knowledge source.
class GraphView {
  constructor() {
    this.turn = null
    this.snapshot = undefined
    el('currentGraph').onclick = () => this.render(false)
    el('wholeGraph').onclick = () => this.render(true)
  }

  load(snapshot) {
    this.snapshot = snapshot
    if (this.turn) this.update(this.turn)
  }

  update(turn) {
    this.turn = turn
    const hasPath = !!turn?.evidence_graph.links.length
    const events = turn?.status === 'recorded' ? turn.situation.events : []
    const last = events.at(-1)
    this.event = events.find(e=>e.turn===last.turn && e.mode==='reported') || last
    el('currentGraph').disabled = !hasPath && !this.event
    el('currentGraph').textContent = this.event ? '会话事件' : '本轮路径'
    el('wholeGraph').disabled = !this.snapshot
    this.render(!hasPath && !this.event)
  }

  render(all) {
    const t = this.turn
    el('diagram').replaceChildren()
    el('inspection').replaceChildren()
    el('inspection').hidden = true
    el('graphPanel').hidden = !t
    if (!t) return
    el('currentGraph').setAttribute('aria-pressed', String(!all))
    el('wholeGraph').setAttribute('aria-pressed', String(all))
    el('graphHeading').textContent = !all && this.event ? '会话事件图' : '知识图谱'
    if (!all && this.event) {
      this.drawEvent(this.event)
      el('graphHint').textContent = '来自本次对话 · 本轮没有引用法条'
      return
    }

    const graph = all ? this.snapshot : t.evidence_graph
    if (!graph) {
      el('graphHint').textContent = this.snapshot === null ? '领域图谱暂时无法加载。' : '正在加载图谱…'
      return
    }
    const hasPath = !!t.evidence_graph.links.length
    const count = graph.nodes.length+' 个节点 · '+graph.links.length+' 条关系'
    const note = all ? (hasPath ? '彩色为本轮路径' : '仅浏览，本轮未引用') : '点节点核对出处'
    el('graphHint').textContent = count+' · '+note
    this.drawKnowledge(graph, t)
  }

  drawKnowledge(graph, t) {
    const active = new Set(t.evidence_graph.nodes.map(n => n.id))
    const direct = new Set(t.support_ids)
    const current = new Set(t.evidence_graph.links.map(this.edgeKey))
    const issues = graph.nodes.filter(n => n.kind === 'Issue')
    const articles = graph.nodes.filter(n => n.kind === 'Article')
    const laws = graph.nodes.filter(n => n.kind === 'Law')
    // Keep the current small legal ontology legible. The public snapshot supplies
    // all IDs, names and endpoints; positions never determine a relationship.
    articles.sort((a,b) => a.name.length-b.name.length || a.name.localeCompare(b.name,'zh'))
    const rank = n => {
      const targets = graph.links.filter(e => e.left === n.id)
      return targets.reduce((sum,e) => sum+articles.findIndex(a => a.id === e.right),0) / (targets.length || 1)
    }
    issues.sort((a,b) => rank(a)-rank(b))
    const height = Math.max(164, Math.max(issues.length,articles.length,laws.length)*116)
    const points = []
    const column = (nodes, x, color, label) => nodes.forEach((node,i) => {
      const y = height/2 + (i-(nodes.length-1)/2)*116
      const selected = direct.has(node.id)
      const caption = node.kind !== 'Article' || !active.has(node.id)
        ? label : selected ? '回答依据' : '关联条文'
      const split = node.name.indexOf('未',2)
      const cut = split>0 ? split : node.name.length-4
      const lines = node.name.length>5 ? [node.name.slice(0,cut),node.name.slice(cut)] : [node.name]
      points.push({node,x,y,caption,lines,color,selected,dim:active.size>0 && !active.has(node.id)})
    })
    column(issues,58,'green','情形')
    column(articles,220,'blue','条文')
    column(laws,382,'gold','法律')
    const edges = graph.links.map(edge => ({
      ...edge, label:this.relation(edge),
      dim: current.size>0 && !current.has(this.edgeKey(edge))
    }))
    this.draw(points,edges,height,'情形、条文和法律之间的知识图谱',point => {
      this.inspect(point,graph,direct.has(point.node.id),active.has(point.node.id))
    })
  }

  relation(edge) {
    return ({REFERENCES:'引用',PART_OF:'属于'})[edge.predicate] || edge.predicate
  }

  edgeKey(edge) {
    return [edge.left,edge.predicate,edge.right].join('/')
  }

  inspect(point,graph,support,onPath) {
    const panel = el('inspection'), node = point.node
    panel.replaceChildren()
    panel.hidden = false
    const head = add(panel,'div','','row')
    add(head,'b',node.name+' · '+(support?'回答依据':onPath?'本轮路径':'领域知识'))
    const close = chip(head,'收起',()=>{ panel.hidden=true;point.element.focus() })
    close.setAttribute('aria-label','收起节点详情')
    if (node.description) add(panel,'p',node.description)
    const neighbors = graph.links.filter(e=>e.left===node.id || e.right===node.id)
    for (const e of neighbors) {
      const from=graph.nodes.find(n=>n.id===e.left), to=graph.nodes.find(n=>n.id===e.right)
      const rel=this.relation(e)
      add(panel,'p',from.name+' → '+rel+' → '+to.name,'muted')
    }
    for (const source of node.sources) {
      if (!source.document.startsWith('https://')) continue
      const link=add(add(panel,'p',''),'a',source.locator+' · '+source.version+' ↗')
      link.href=source.document
      link.target='_blank'
      link.rel='noopener noreferrer'
    }
  }

  drawEvent(e) {
    const facts = [
      ...e.who.map(p=>[p.role,p.mention]),
      ['发生时间',e.when.occurred],['涉及时间',e.when.effective],['持续',e.when.duration],
      ['地点',e.where],['原因',e.why],['方式',e.how]
    ].filter(([,text])=>text)
    const height = Math.max(150,Math.ceil(facts.length/2)*112)
    const center = {node:{id:e.id,name:e.what},x:220,y:height/2,caption:e.mode==='reported'?'转述':e.polarity==='denied'?'否定':e.polarity==='unknown'?'不确定':'陈述',lines:[e.what],color:'green'}
    const points = [center], edges = []
    facts.forEach(([label,value],i)=>{
      const id='mention'+i
      const count=Math.ceil((facts.length-i%2)/2)
      const y=height/2+(Math.floor(i/2)-(count-1)/2)*112
      const short=value.length>10?value.slice(0,9)+'…':value
      points.push({node:{id,name:value},x:i%2===0?56:384,y,caption:label,
        lines:short.length>5?[short.slice(0,5),short.slice(5)]:[short],color:i<e.who.length?'blue':'gold'})
      edges.push({left:e.id,right:id,label:''})
    })
    this.draw(points,edges,height,'本轮用户陈述的事件及其参与人和细节',()=>reveal(e))
  }

  draw(points,edges,height,title,onClick) {
    const palette={
      green:['#10695c','#07574b','#ffffff','#c7eee5'],
      blue:['#e4efff','#567fae','#184977','#375f8d'],
      gold:['#fff0d4','#c69145','#7b4612','#8d551b']
    }
    function svg(parent,tag,attrs,content) {
      const node=document.createElementNS('http://www.w3.org/2000/svg',tag)
      for(const [k,v] of Object.entries(attrs)) node.setAttribute(k,v)
      if(content!==undefined) node.textContent=content
      parent.append(node)
      return node
    }
    const canvas=svg(el('diagram'),'svg',{viewBox:'0 0 440 '+height,role:'group','aria-label':title})
    const marker=svg(svg(canvas,'defs',{}),'marker',{id:'tip',viewBox:'0 0 8 8',refX:7,refY:4,
      markerWidth:5,markerHeight:5,orient:'auto'})
    svg(marker,'path',{d:'M0 0L8 4L0 8Z',fill:'#4f807b'})
    const byId=new Map(points.map(p=>[p.node.id,p]))
    for(const edge of edges) {
      const a=byId.get(edge.left), b=byId.get(edge.right)
      if(!a || !b) continue
      const dx=b.x-a.x, dy=b.y-a.y, len=Math.hypot(dx,dy)
      const g=svg(canvas,'g',{class:edge.dim?'dim':'','data-edge':edge.predicate||'event'})
      svg(g,'title',{},a.node.name+' '+edge.label+' '+b.node.name)
      svg(g,'line',{x1:a.x+dx*45/len,y1:a.y+dy*45/len,x2:b.x-dx*50/len,y2:b.y-dy*50/len,
        stroke:'#4f807b','stroke-width':1.9,'marker-end':'url(#tip)'})
      if(edge.label) {
        const x=(a.x+b.x)/2, y=(a.y+b.y)/2
        svg(g,'rect',{x:x-19,y:y-11,width:38,height:22,rx:6,fill:'#f7faf9'})
        svg(g,'text',{x,y,'font-size':13,fill:'#416665'},edge.label)
      }
    }
    for(const p of points) {
      const [fill,stroke,ink,muted]=p.dim ? ['#f1f4f3','#b7c8c5','#637876','#647976'] : palette[p.color]
      const g=svg(canvas,'g',{transform:'translate('+p.x+' '+p.y+')',tabindex:0,role:'button',
        class:p.dim?'dim':'','data-node':p.node.id,'aria-label':p.caption+' '+p.node.name})
      p.element=g
      svg(g,'title',{},p.node.name)
      svg(g,'circle',{r:48,fill:'none',stroke:p.selected?'#88abd5':'none','stroke-width':2,class:'halo'})
      svg(g,'circle',{r:43,fill,stroke,'stroke-width':1.5})
      svg(g,'text',{x:0,y:p.lines.length===2?-19:-12,'font-size':12,fill:muted},p.caption)
      p.lines.forEach((line,i)=>svg(g,'text',{x:0,y:p.lines.length===2?i*18:10,
        fill:ink,'font-size':line.length>=5?13.5:16,'font-weight':650},line))
      g.onclick=()=>onClick(p)
      g.onkeydown=ev=>{
        if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();onClick(p)}
      }
    }
  }
}
