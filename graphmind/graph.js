// Local workbench only. The knowledge view draws snapshot edges; the event view
// is a separate projection of the user's 5W1H fields, never a knowledge source.
class GraphView {
  constructor() {
    this.turn = null
    this.request = 0
    el('browse').onsubmit = e => {
      e.preventDefault()
      const term = el('browseTerm').value.trim()
      if (term) this.explore({term})
    }
    for(const term of ['加班费','工伤认定','年假','仲裁时效']){
      chip(el('examplesKG'),term,()=>{
        el('browseTerm').value=term
        this.explore({term})
      })
    }
    this.snapshot = undefined
    el('currentGraph').onclick = () => this.render(false)
    el('wholeGraph').onclick = () => this.render(true)
  }

  load(snapshot) {
    this.snapshot = snapshot
    this.update(this.turn)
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
    ++this.request
    el('explorer').hidden = !all
    el('mapNav').hidden = !all
    el('mapNav').replaceChildren()
    el('graphResults').replaceChildren()
    el('browseTerm').value = ''
    const t = this.turn
    el('diagram').replaceChildren()
    el('inspection').replaceChildren()
    el('inspection').hidden = true
    el('graphPanel').hidden = !t && !all
    if (!t && !all) return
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
    if(all) {
      this.overview(graph)
      return
    }
    el('graphHint').textContent = '本轮 '+graph.nodes.length+' 个节点 · '+graph.links.length+' 条关系'+(this.snapshot?'　全图 '+this.snapshot.nodes.length.toLocaleString('zh-CN')+' 个节点 · '+this.snapshot.links.length.toLocaleString('zh-CN')+' 条关系':'')+'　点节点核对出处'
    this.drawKnowledge(graph, t)
  }

  overview(graph) {
    const stats = el('mapStats')
    stats.replaceChildren()
    const groups = graph.nodes.map((n,i)=>({ ...n, i, children:[] }))
    const laws = groups.filter(n=>n.kind==='Law')
    for(const [from,rel,to] of graph.links){
      if(rel==='PART_OF') groups[to].children.push(groups[from])
    }
    for (const [value,label] of [[groups.length,'节点'],[graph.links.length,'关系'],[laws.length,'份文件']]){
      const item=add(stats,'span','')
      add(item,'b',value.toLocaleString('en-US'))
      item.append(' '+label)
    }
    // Place each text with its parent document. The center contains the
    // shared vocabulary. All displayed edges come from the public snapshot.
    const canvas=add(el('diagram'),'canvas','劳动权益知识图谱，可使用上方搜索框查看节点')
    const colors={Law:'#10564d',Chapter:'#138b82',Article:'#5486c4',Annex:'#5486c4',
      Issue:'#e69438',Actor:'#8e5aac',Concept:'#8e5aac'}
    const W=500,H=420
    canvas.width=W*3
    canvas.height=H*3
    const ctx=canvas.getContext('2d')
    ctx.scale(3,3)
    function spiral(nodes,x,y,step){
      nodes.forEach((p,k)=>{
        const a=k*2.39996, r=step*Math.sqrt(k+2)
        p.x=x+r*Math.cos(a)
        p.y=y+r*Math.sin(a)
      })
    }
    laws.sort((a,b)=>b.children.length-a.children.length)
    laws.forEach((p,i)=>{
      const inner=i<9
      const angle=2*Math.PI*(inner?i/9:(i-9)/Math.max(1,laws.length-9))-Math.PI/2
      p.x=W/2+Math.cos(angle)*(inner?129:214)
      p.y=H/2+Math.sin(angle)*(inner?111:176)
      spiral(p.children,p.x,p.y,inner?3.55:3.34)
    })
    spiral(groups.filter(p=>p.x===undefined),W/2,H/2,5.4)
    for(const [from,rel,to] of graph.links){
      const p=groups[from], q=groups[to]
      ctx.beginPath()
      ctx.strokeStyle=({MENTIONS:'#2c5b8c0b',REFERENCES:'#d880223b',CITES:'#20866d5f'})[rel]||'#20777137'
      ctx.lineWidth=0.55
      ctx.moveTo(p.x,p.y)
      ctx.lineTo(q.x,q.y)
      ctx.stroke()
    }
    for(const p of groups){
      ctx.beginPath()
      ctx.fillStyle=colors[p.kind]
      ctx.arc(p.x,p.y,({Law:4.6,Issue:2.3,Concept:2.5,Actor:2.5,Chapter:1.95})[p.kind]||1.45,0,Math.PI*2)
      ctx.fill()
    }
    ctx.font='600 12px system-ui'
    ctx.textAlign='center'
    ctx.lineWidth=4
    ctx.lineJoin='round'
    ctx.strokeStyle='#f7faf9'
    ctx.fillStyle='#15443f'
    for(const p of laws.slice(0,9).filter(p=>p.name.length<=6)){
      ctx.strokeText(p.name,p.x,p.y+17)
      ctx.fillText(p.name,p.x,p.y+17)
    }
    const legend=add(el('diagram'),'div','','key')
    for(const [kind,title] of Object.entries({Law:'文件',Chapter:'章节',Article:'条文及附录',Issue:'议题',Actor:'主体与概念'})){
      add(legend,'span',title).style.setProperty('--dot',colors[kind])
    }
    const hint='点击节点或搜索查看关联 · 浏览图谱不会改变本轮引用'
    el('graphHint').textContent=hint
    function nearest(e){
      const x=e.offsetX*W/canvas.clientWidth,y=e.offsetY*H/canvas.clientHeight
      let best=10,result
      for(const p of groups){
        const distance=Math.hypot(x-p.x,y-p.y)
        if(distance<best){best=distance;result=p}
      }
      return result
    }
    canvas.onpointermove=e=>{el('graphHint').textContent=nearest(e)?.name||hint}
    canvas.onpointerleave=()=>{el('graphHint').textContent=hint}
    canvas.onclick=e=>{
      const n=nearest(e)
      if(n) this.explore({node_id:n.id})
    }
  }

  async explore(params) {
    const ticket=++this.request
    const hint=el('graphHint')
    hint.textContent='正在查找节点…'
    try {
      const graph=await api('explore/labor_rights?'+new URLSearchParams(params))
      if(ticket!==this.request) return
      const nav=el('mapNav'), results=el('graphResults'), detail=el('inspection')
      for(const id of ['diagram','mapNav','graphResults','inspection']) el(id).replaceChildren()
      detail.hidden=true
      chip(nav,'返回全图',()=>this.render(true))
      const center=graph.nodes[0]
      if(!center){hint.textContent='没有匹配节点，请换个关键词。';return}
      if(graph.candidates[0]?.method==='ngram'){
        add(results,'small','相似候选')
        for(const n of graph.candidates) chip(results,n.name,()=>this.explore({node_id:n.id}))
      }
      const offset=Number(params.offset||0)
      const page=i=>this.explore({node_id:center.id,offset:i})
      if(offset>0) chip(nav,'上一页',()=>page(offset-6))
      if(offset+6<graph.total) chip(nav,'下一页',()=>page(offset+6))
      const count=graph.total ? (offset+1)+'–'+Math.min(offset+6,graph.total)+' / '+graph.total : '0'
      add(nav,'small',count+' 个相邻节点')
      hint.textContent='沿箭头查看关系 · 点击外围节点继续探索'
      const types={Issue:'议题',Law:'文件',Chapter:'章节',Article:'条文',Actor:'主体',Concept:'概念',Annex:'附录'}
      const height=Math.max(156,Math.ceil((graph.nodes.length-1)/2)*112)
      const points=graph.nodes.map((node,i)=>{
        const pos=i-1, rows=Math.ceil((graph.nodes.length-1-pos%2)/2)
        const x=i===0?220:pos%2===0?56:384
        const y=height/2+(i===0?0:Math.floor(pos/2)-(rows-1)/2)*112
        let label=node.name, caption=types[node.kind]
        if(node.kind==='Article'){
          const law=node.name.slice(0,-node.properties.label.length)
          caption=law.endsWith('）')?law.slice(-5):law.length>6?law.slice(0,5)+'…':law
          label=node.properties.label
        } else if(node.kind==='Chapter') label=node.description
        if(label.length>10) label=label.slice(0,9)+'…'
        return {node,x,y,caption,lines:label.length>5?[label.slice(0,5),label.slice(5)]:[label],
          color:i===0?'green':node.kind==='Article'?'blue':'gold'}
      })
      const edges=graph.links.map(e=>({...e,label:this.relation(e)}))
      this.draw(points,edges,height,center.name+'的关联图',p=>{
        if(p.node.id===center.id) detail.hidden=!detail.hidden
        else this.explore({node_id:p.node.id})
      })
      detail.hidden=false
      add(detail,'b',center.name+' · '+types[center.kind])
      if(center.properties.excluded) add(detail,'p',center.properties.excluded,'flag')
      if(center.description) add(detail,'p',center.description)
      if(center.kind==='Issue') add(detail,'p','议题索引，仅供查找条文。')
      if(center.properties.chapter) add(detail,'small',[center.properties.chapter,center.properties.section].filter(Boolean).join(' · '))
      for(const source of center.sources){
        if(!source.document.startsWith('https://')) continue
        const line=add(detail,'p','')
        const a=add(line,'a',source.locator+' ↗')
        const date=add(line,'small','  '+source.version)
        date.style.whiteSpace='nowrap'
        a.href=source.document
        a.target='_blank'
        a.rel='noopener noreferrer'
      }
      if(center.source_count>center.sources.length) add(detail,'small','共 '+center.source_count+' 处来源，列出前 3 处。')
    } catch(e) {
      if(ticket===this.request) hint.textContent='图谱查询失败，请重新搜索。'
    }
  }

  drawKnowledge(graph, t) {
    const active = new Set(t.evidence_graph.nodes.map(n => n.id))
    const direct = new Set(t.support_ids)
    const current = new Set(t.evidence_graph.links.map(this.edgeKey))
    const issues = graph.nodes.filter(n => n.kind === 'Issue')
    const articles = graph.nodes.filter(n => n.kind === 'Article')
    const laws = graph.nodes.filter(n => n.kind === 'Law')
    // This view only receives the active evidence path. The snapshot supplies
    // all IDs, names and endpoints; positions never determine a relationship.
    const order = new Map(t.evidence.map((n,i)=>[n.id,i]))
    articles.sort((a,b) => Number(direct.has(b.id))-Number(direct.has(a.id)) || order.get(a.id)-order.get(b.id))
    laws.sort((a,b) => {
      const source=n=>articles.findIndex(x=>graph.links.some(e=>e.left===x.id&&e.right===n.id))
      return source(a)-source(b)
    })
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
      const caption = node.kind==='Law' ? Object.fromEntries(node.properties).category||label
        : node.kind !== 'Article' || !active.has(node.id) ? label : selected ? '回答依据' : '关联条文'
      const name = Object.fromEntries(node.properties).label || node.name
      const split = name.indexOf('未',2)
      const cut = split>0 ? split : Math.floor(name.length/2)
      const lines = name.length>5 ? [name.slice(0,cut),name.slice(cut)] : [name]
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
    return ({REFERENCES:'引用',PART_OF:'属于',IN_CHAPTER:'所在章',MENTIONS:'提及',CITES:'援引',REPEALS_PARA_1:'废止首款'})[edge.predicate] || edge.predicate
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
        const w=Math.max(38,edge.label.length*14+6)
        svg(g,'rect',{x:x-w/2,y:y-11,width:w,height:22,rx:6,fill:'#f7faf9'})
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
