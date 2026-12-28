'use strict'
const el=id=>document.getElementById(id)
const data=JSON.parse(el('data').textContent)
function add(parent,tag,text='',cls=''){
  const n=document.createElement(tag)
  n.className=cls
  n.textContent=text
  parent.append(n)
  return n
}
function button(parent,text,fn,pressed,cls=''){
  const b=add(parent,'button',text,cls)
  b.type='button'
  b.onclick=fn
  if(pressed!==undefined)b.setAttribute('aria-pressed',String(pressed))
  return b
}
function clear(id){
  const n=el(id)
  n.replaceChildren()
  return n
}
function select(page){
  for(const key of ['Case','Map','Stats']){
    el(key.toLowerCase()+'Page').hidden=key!==page
    el('show'+key).setAttribute('aria-pressed',String(page===key))
  }
  el('help').textContent=page==='Case'&&!custom?'案例回放　·　← → 切换步骤　·　条文节点可点选':'资料用于研究演示，不能据此判定个案'
  if(page==='Map'&&!el('diagram').children.length)overview()
  if(page==='Stats')scores('holdout')
  if(page==='Case')drawLines()
}
el('showCase').onclick=()=>select('Case')
el('showMap').onclick=()=>select('Map')
el('showStats').onclick=()=>select('Stats')
el('full').hidden=!document.fullscreenEnabled
el('full').onclick=async()=>{
  try{if(document.fullscreenElement)await document.exitFullscreen()
    else await document.documentElement.requestFullscreen()
  }catch{el('full').hidden=true}
}
document.onfullscreenchange=()=>{el('full').textContent=document.fullscreenElement?'退出全屏':'全屏'}
el('product').textContent=data.title+' · 开题演示'
const service=data.cloud==='siliconflow'?'硅基流动':data.cloud==='openai'?'OpenAI':'本机模型'
el('mode').textContent=data.cloud?service+' · 按需调用':data.live?'本机运行':'离线回放'
el('back').hidden=!data.workbench
el('source').textContent=data.counts.Law+' 份文件 · '+data.counts.Article.toLocaleString('en-US')+' 条正文 · 快照 '+data.version.slice(0,10)
el('closeDoc').onclick=()=>el('original').close()

let preferredView='',dimension='Who'
let caseId=0,step=0,custom=false,historyRows=[],requestId=0,connecting=[],busy=false
const draft=new DraftCompletion(el('draft'))
draft.catalog=data.prompts.dialogue||[]
draft.patterns=data.prompts.patterns||[]
const states={clarify:'待确认',references:'有直接依据',recorded:'仅记录事件',out_of_scope:'超出场景',uncertain:'信息不足',conflict:'说法冲突',missing_evidence:'依据不足'}
function reset(index){
  ++requestId
  preferredView=''
  dimension='Who'
  busy=false
  custom=index<0
  caseId=index
  step=0
  historyRows=[]
  el('title').textContent=custom?'说说你遇到的事':data.cases[index].title
  const tabs=clear('cases')
  data.cases.forEach((v,i)=>button(tabs,v.name,()=>reset(i),index===i))
  if(data.live)button(tabs,'自由提问',()=>reset(-1),custom)
  el('guide').hidden=custom
  el('entry').hidden=!custom
  el('tip').hidden=true
  el('draft').value=''
  draft.hide()
  render()
}
function move(next){
  if(custom||next<0||next>=data.cases[caseId].rows.length)return
  step=next
  render()
}
el('reset').onclick=()=>reset(caseId)
el('prev').onclick=()=>move(step-1)
document.addEventListener('keydown',e=>{
  if(el('casePage').hidden||custom||el('original').open||e.altKey||e.ctrlKey||e.metaKey)return
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
    e.preventDefault()
    move(step+(e.key==='ArrowLeft'?-1:1))
  }
})
function render(){
  const plan=custom?[]:data.cases[caseId].rows
  const rows=custom?historyRows:plan.slice(0,step+1)
  const row=rows.at(-1),previous=rows.at(-2)
  const thread=clear('conversation')
  let earlier
  if(rows.length>2){
    earlier=add(thread,'details')
    add(earlier,'summary','展开之前的 '+(rows.length-2)+' 轮对话','earlier')
  }
  rows.forEach((r,i)=>{
    const parent=i<rows.length-2?earlier:thread
    add(parent,'div',r.question,'bubble mine')
    add(parent,'div',r.current.message,'bubble')
  })
  el('progress').textContent=custom?rows.length+' / 8 轮':'第 '+rows.length+' / '+plan.length+' 步'
  if(!custom){
    const bar=clear('steps')
    plan.forEach((r,i)=>button(bar,r.label,()=>move(i),i===step))
    el('prev').disabled=step===0
    const next=plan[step+1]
    el('advance').textContent=next?next.question+'　→':'下个案例　→'
    el('advance').onclick=()=>next?move(step+1):reset((caseId+1)%data.cases.length)
  }else{
    const controls=clear('answers')
    draft.context=row?.choices||[]
    const limit=rows.length>=8
    el('draft').disabled=el('send').querySelector('button').disabled=limit||busy
    if(!limit&&!busy){
      const choices=row?row.choices:data.cases.map(c=>c.rows[0].question)
      for(const value of choices)button(controls,value,()=>{
        el('draft').value=value
        el('draft').focus()
        draft.hide()
      })
    }
    if(limit)add(controls,'small','已到 8 轮，可重新开始。')
    if(!row)add(thread,'div','可以从合同、加班、年假或工伤申请聊起。请用虚构情境，避免输入个人信息。','bubble')
  }
  inspect(row,previous)
  modelTools(row)
  thread.scrollTop=thread.scrollHeight
}

// 展示在右侧。普通发言只走本机，必须本人点击对应按钮才触发一次云端请求。
function modelTools(row){
  const box=clear('modelTools')
  box.hidden=true
  if(!data.cloud||!custom||!row||busy)return
  const first=historyRows.length===1
  const canSuggest=row.current.status==='out_of_scope'
  if(!first&&!canSuggest)return
  box.hidden=false
  add(box,'h3',service+' · '+data.model)
  add(box,'p','点击后会将本句发往云端，选条时还会发送最多三段公开原文。可能计费，请勿提交个人信息。','note')
  if(canSuggest)button(box,'发送本句，建议问法',()=>ask(historyRows.map(r=>r.question),true))
  if(!first)return
  const describe=()=>{
    const {titles,position}=row.selection
    add(box,'p',!titles.length?'没有候选，未调用模型。':position===0?'模型放弃选择。':
      position?'模型选择第 '+position+' 条候选，仅供比较，不改变回答。':'模型返回无效编号，已忽略。','note')
    titles.forEach((title,i)=>add(box,position===i+1?'strong':'p',(i+1)+'　'+title))
  }
  if(row.selection){describe();return}
  const pick=button(box,'发送本句与候选，比较选条',async()=>{
    pick.disabled=true
    pick.textContent='正在比较…'
    const ticket=requestId
    try{
      const response=await fetch('/api/select',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({domain:data.domain,messages:[row.question]})})
      if(!response.ok)throw Error()
      const result=await response.json()
      if(ticket!==requestId)return
      row.selection=result
      modelTools(row)
    }catch{
      if(ticket===requestId)pick.textContent='本次未完成，原回答已保留'
    }
  })
}

function explain(text){
  el('tip').hidden=false
  el('tip').textContent=text
}
async function ask(messages,proposal=false){
  if(busy)return
  const ticket=++requestId
  busy=true
  draft.hide()
  el('tip').hidden=true
  render()
  try{
    const response=await fetch(proposal?'/api/rephrase':'/api/dialogue',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({domain:data.domain,messages})
    })
    if(!response.ok)throw Error()
    const result=await response.json()
    if(ticket!==requestId)return
    if(proposal){
      if(result.proposal){
        explain(service+'建议了一个新问题。确认后会从空白会话开始。')
        button(el('tip'),'另起一轮问“'+result.proposal+'”',()=>{
          reset(-1)
          ask([result.proposal])
        })
      }else explain(service+'未返回有效建议，原对话已保留。')
    }else{
      historyRows.push({...result,question:messages.at(-1)})
      el('draft').value=''
      if(data.model&&!data.cloud&&result.current.status==='out_of_scope'){
        explain('可将刚发送的这一句交给本机模型 '+data.model+' 选择问法。')
        button(el('tip'),'试试改写',()=>ask(messages,true))
      }
    }
  }catch{
    if(ticket===requestId)explain('请求未完成。请检查本机服务，或切回案例推演。')
  }finally{
    if(ticket===requestId){busy=false;render()}
  }
}
el('send').onsubmit=e=>{
  e.preventDefault()
  const text=el('draft').value.trim()
  if(custom&&text&&!draft.composing)ask([...historyRows.map(r=>r.question),text])
}

function display(row,value){
  return value==null?'未确认':typeof value==='boolean'?(value?'是':'否'):row.values[value]||String(value)
}
function inspect(row,prev){
  const t=row?.current
  const facts=clear('facts'), detail=clear('detail'), panel=clear('inspect'), tabs=clear('views')
  connecting=[]
  el('status').textContent=states[t?.status]||'等待输入'
  if(!t){
    add(panel,'h3','发送后查看本轮事件与依据')
    add(panel,'p','只有确认的条件会参与条文筛选。缺少关键信息时先追问。','note')
    add(panel,'p',data.cloud?'云模型默认不发送内容。提交问题后，可单独选择建议问法或首轮选条实验。':data.model?'可选口语改写 · '+data.model:'当前使用规则抽取和图谱核验，未启用大模型。','note')
    return
  }
  if(['references','clarify','uncertain'].includes(t.status)){
    for(const [key,label] of Object.entries(row.labels)){
      if(!(key in t.facts)&&row.pending!==key)continue
      const changed=t.changed.includes(key)
      const line=add(facts,'span',label,changed?'changed':'')
      if(changed&&prev)add(line,'del',' '+display(prev,prev.current.facts[key]))
      add(line,'b',display(row,t.facts[key]))
    }
  }
  const lost=t.situation.superseded.filter(e=>prev?.current.situation.events.some(p=>p.id===e.id))
  const expired=lost.filter(e=>!t.situation.events.some(next=>next.replaces===e.id))
  if(expired.length)add(facts,'span','已撤回 · '+expired.map(e=>e.source.text).join('、'),'changed')
  const events=t.situation.events
  const canExplore=t.relations?.nodes.some(n=>n.kind==='Event')
  const hasTree=!!t.relations?.bindings?.length
  function focus(view){
    tabs.replaceChildren()
    detail.replaceChildren()
    panel.replaceChildren()
    connecting=[]
    const tab=(label,key)=>button(tabs,label,()=>{
      preferredView=key
      focus(key)
    },view===key)
    if(hasTree)tab('5W1H 分类','classes')
    tab('事件图','events')
    if(canExplore)tab('关系图','relations')
    if(t.support_ids.length)tab('引用路径','evidence')
    if(view==='classes')classification(t,panel,detail)
    else if(view==='evidence')path(t,prev?.current,panel,detail)
    else if(view==='relations')relationView(t,panel,detail)
    else if(events.length)eventView(events,panel,detail)
    else add(panel,'p',row.pending?'还缺“'+row.labels[row.pending]+'”这一条件。':'这轮没有可用于判断的新事件。','note')
    if(view==='events'&&!t.support_ids.length)add(detail,'p',t.status==='recorded'?'只记录转述内容，暂不认定新的法律事实。':'本轮未引用条文。','note')
    drawLines()
  }
  if(preferredView==='relations'&&canExplore)focus('relations')
  else if(preferredView==='classes'&&hasTree)focus('classes')
  else if(preferredView==='events')focus('events')
  else focus(t.support_ids.length?'evidence':hasTree?'classes':'events')
}

function classification(t,panel,detail){
  const bindings=t.relations.bindings
  const events=new Map(t.situation.events.map(e=>[e.id,e]))
  const names={Who:'参与方',What:'事项',When:'时间',Where:'位置',Why:'原因',How:'方式'}
  const tax=data.taxonomy
  const nav=add(panel,'div','','taxnav')
  const content=add(panel,'div','','taxcontent')
  function describe(b){
    const ev=events.get(b.subject)
    if(ev){
      const mode={reported:'转述',inferred:'推测',stated:'陈述'}[ev.mode]
      const state={denied:' · 否定',unknown:' · 未知'}[ev.polarity]||''
      return '第'+ev.turn+'轮 · '+mode+state
    }
    if(b.scope==='rule')return '答复规则'
    return t.evidence.find(a=>a.id===b.subject)?.name||'原文'
  }
  function choose(root){
    dimension=root
    nav.replaceChildren()
    content.replaceChildren()
    detail.replaceChildren()
    for(const key of Object.keys(tax)){
      const count=bindings.filter(b=>b.dimension===key).length
      const btn=button(nav,'',()=>{preferredView='classes';choose(key)},key===root)
      add(btn,'strong',key)
      add(btn,'small',names[key]+' '+count+'条')
    }
    const selected=bindings.filter(b=>b.dimension===root)
    if(!selected.length)add(content,'p','当前没有这一类信息。未提及的内容保留为空。','note')
    const groups=[...new Set(selected.map(b=>b.category))]
    for(const group of groups){
      const part=add(content,'details','','taxgroup')
      part.open=group!=='文本位置'
      const list=selected.filter(b=>b.category===group)
      add(part,'summary',group+'　'+list.length)
      for(const b of list){
        const ev=events.get(b.subject)
        const article=t.evidence.find(a=>a.id===b.subject||a.id===b.target)
        const row=add(part,'div','','taxrow')
        const heading=add(row,'div')
        add(heading,'b',b.kind)
        if(b.dimension==='Who'&&b.action)add(heading,'small',b.action)
        if(b.kind==='原文链接'&&article){
          const link=add(row,'a','打开原文 ↗')
          link.href=article.sources[0].document
          link.target='_blank'
          link.rel='noreferrer'
        }else add(row,'span',b.value)
        const label=describe(b)
        if(article){
          const quote=t.highlights.find(([key])=>key===article.id)?.[1]
          button(row,label+' ↗',()=>openArticle(article,article.description.split(b.value).length===2?b.value:quote))
        }else if(ev){
          button(row,label,()=>{
            detail.replaceChildren()
            add(detail,'small',label+' · '+ev.what)
            add(detail,'p',ev.source.text,'quote')
          })
        }else add(row,'small',label)
      }
    }
    const all=add(content,'details','','taxindex')
    add(all,'summary','查看 '+root+' 的全部分类')
    for(const [k,types] of Object.entries(tax[root])){
      const row=add(all,'p')
      add(row,'strong',k+'　')
      add(row,'span',types.join('、'))
    }
  }
  choose(dimension)
}

// Walk typed edges in the active turn only. Inverse labels read left to right.
function relationView(t,panel,detail){
  const {nodes,links}=t.relations
  const byId=new Map(nodes.map(n=>[n.id,n]))
  const events=new Map(t.situation.events.map(e=>[e.id,e]))
  const rule=nodes.find(n=>n.kind==='Rule')
  const labels={
    occurred_at:'发生时间',effective_at:'涉及时间',lasted:'持续时长',located_at:'发生地点',
    stated_reason:'陈述的原因',via:'方式',content:'原话内容',establishes:'确认条件',
    qualifies:'补充说明',before:'先于',causes:'陈述的因果',about:'对应议题',
    supported_by:'引用依据',responds_with:'对应答复',requires:'满足条件'
  }
  const kinds={Event:'事件',Condition:'已确认条件',Participant:'参与者',Rule:'匹配的规则'}
  const describe=n=>n.kind==='Event'?({reported:'转述 · ',inferred:'推测 · '}[n.mode]||'')+
    ({denied:'否定 · ',unknown:'未知 · '}[n.polarity]||'')+n.name:n.name
  const picker=add(panel,'div','','tools')
  picker.style.marginBottom='10px'
  const stage=add(panel,'div')
  const choices=[]
  for(const ev of events.values())choices.push([ev.id,'第'+ev.turn+'轮 '+ev.what])
  if(rule)choices.push([rule.id,'匹配规则'])
  const buttons=choices.map(([id,label])=>button(picker,label,()=>show(id)))
  function show(id){
    stage.replaceChildren()
    detail.replaceChildren()
    connecting=[]
    buttons.forEach((b,i)=>b.setAttribute('aria-pressed',String(choices[i][0]===id)))
    const center=byId.get(id)
    const [left,mid,right]=diagram(stage)
    const hub=cell(mid,kinds[center.kind],describe(center),'hub')
    const event=events.get(id)
    function origin(ev){
      detail.replaceChildren()
      add(detail,'small','第 '+ev.turn+' 轮原话 · '+({affirmed:'肯定',denied:'否定',unknown:'不确定'})[ev.polarity])
      add(detail,'p',ev.source.text,'quote')
    }
    if(event)origin(event)
    if(center.kind==='Rule'){
      add(detail,'small','本轮条件对应的答复 · 点蓝色节点核对引用')
      add(detail,'p',t.message,'quote')
    }else if(!event)add(detail,'small','点相邻事件查看当轮原话。')
    let count=0
    for(const edge of links){
      if(edge.left!==id&&edge.right!==id)continue
      const incoming=edge.right===id
      const fromLeft=edge.predicate==='requires'?!incoming:incoming
      const other=byId.get(incoming?edge.left:edge.right)
      if(other.kind==='Response')continue
      const label=edge.role||labels[edge.predicate]||edge.predicate
      let action
      if(kinds[other.kind])action=()=>show(other.id)
      if(other.kind==='Evidence'){
        const article=t.evidence.find(a=>a.id===other.id)
        if(article)action=()=>openArticle(article,edge.quote||undefined)
      }
      const side=cell(fromLeft?left:right,label,describe(other),
        other.kind==='Evidence'?'article':other.kind==='Condition'?'law':'',action)
      if(edge.source)side.title='第 '+edge.turn+' 轮 · '+edge.source.text
      connecting.push(fromLeft?[side,hub,true]:[hub,side,true])
      count++
    }
    if(!count)add(stage,'small','暂时没有能从原话确认的关联。')
    drawLines()
  }
  show(rule?.id||events.keys().next().value)
}

function diagram(parent){
  const plot=add(parent,'div','','plot')
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg')
  svg.setAttribute('aria-hidden','true')
  plot.append(svg)
  const wrap=add(plot,'div','','columns')
  return ['col','col mid','col'].map(cls=>add(wrap,'div','',cls))
}
function cell(parent,label,text,cls='',action){
  const n=action?button(parent,'',action,undefined,'cell '+cls):add(parent,'div','','cell '+cls)
  add(n,'small',label)
  add(n,'strong',text)
  return n
}
function drawLines(){
  const svg=el('inspect').querySelector('svg')
  if(!svg)return
  const box=svg.getBoundingClientRect()
  svg.replaceChildren()
  for(const [left,right,directed] of connecting){
    const l=left.getBoundingClientRect(),r=right.getBoundingClientRect()
    const x=l.right-box.left, y=l.top+l.height/2-box.top
    const end=r.left-box.left, v=r.top+r.height/2-box.top
    const path=document.createElementNS(svg.namespaceURI,'path')
    const m=(x+end)/2
    path.setAttribute('d','M '+x+' '+y+' C '+m+' '+y+' '+m+' '+v+' '+end+' '+v+(directed?' m -5 -3 l 5 3 -5 3':''))
    path.setAttribute('stroke',directed?'#468b86':'#75a6a0')
    path.setAttribute('stroke-width','1.7')
    path.setAttribute('fill','none')
    svg.append(path)
  }
}
new ResizeObserver(drawLines).observe(el('inspect'))
function eventView(events,panel,detail){
  function choose(ev){
    panel.replaceChildren()
    detail.replaceChildren()
    connecting=[]
    if(events.length>1){
      const picker=add(panel,'div','','tools')
      picker.style.marginBottom='9px'
      for(const item of events)button(picker,item.what,()=>choose(item),ev.id===item.id)
    }
    const [left,mid,right]=diagram(panel)
    const hub=cell(mid,ev.mode==='reported'?'转述事件':'情境事件',ev.what,'hub')
    const dims=[
      ['谁 · Who',ev.who.map(p=>p.role+'：'+p.mention).join('、')],
      ['何时 · When',[ev.when.occurred,ev.when.effective&&'涉及'+ev.when.effective,ev.when.duration].filter(Boolean).join(' · ')],
      ['何地 · Where',ev.where],
      ['何事 · What',ev.content||ev.source.text],
      ['为何 · Why',ev.why],['方式 · How',ev.how]
    ]
    dims.forEach(([label,value],i)=>{
      const n=cell(i<3?left:right,label,value||'未提及',value?'':'unknown')
      if(value)connecting.push(i<3?[n,hub]:[hub,n])
    })
    add(detail,'small','第 '+ev.turn+' 轮原话 · '+({affirmed:'肯定',denied:'否定',unknown:'不确定'})[ev.polarity])
    add(detail,'p',ev.source.text,'quote')
    drawLines()
  }
  choose(events[0])
}
function openArticle(node,quote){
  el('docTitle').textContent=node.name
  const body=clear('bodyText'), source=node.sources[0], at=quote?node.description.indexOf(quote):-1
  if(at<0)body.textContent=node.description
  else{
    body.append(node.description.slice(0,at))
    add(body,'mark',quote)
    body.append(node.description.slice(at+quote.length))
  }
  el('version').textContent='资料版本 '+source.version
  el('link').href=source.document
  el('original').showModal()
}
function path(t,prev,panel,detail){
  const [left,mid,right]=diagram(panel), map=new Map()
  const graph=t.evidence_graph
  const quotes=new Map(t.highlights)
  const supports=t.support_ids.map(id=>t.evidence.find(n=>n.id===id))
  const articles=[...supports,...t.evidence.filter(n=>!t.support_ids.includes(n.id))]
  const articleNodes=new Map()
  function read(node){
    detail.replaceChildren()
    for(const [id,n] of articleNodes)n.classList.toggle('focus',node.id===id)
    const head=add(detail,'div','','row')
    add(head,'h3',node.name)
    button(head,'核对原文 ↗',()=>openArticle(node,quotes.get(node.id)))
    const old=prev?.highlights?.find(([id])=>id===node.id)
    if(old&&quotes.has(node.id)&&old[1]!==quotes.get(node.id))add(detail,'p','原引用已替换 · '+old[1],'old')
    if(prev?.support_ids?.length&&t.changed.length){
      const retired=prev.evidence.filter(n=>prev.support_ids.includes(n.id)&&!t.support_ids.includes(n.id))
      if(retired.length)add(detail,'p','已撤下 · '+retired.map(n=>n.name).join('、'),'old')
    }
    add(detail,'p',quotes.get(node.id)||(t.support_ids.includes(node.id)?node.description:'关联条文，未作为本轮答复依据。'),'quote')
    const match=t.ranking?.matches.find(m=>m.node_id===node.id)
    add(detail,'p','版本 '+node.sources[0].version+(match?'　·　图谱第 '+match.graph_rank+' 位　·　向量'+(match.vector_rank?'第 '+match.vector_rank+' 位':'未命中'):'') ,'note')
  }
  for(const node of graph.nodes.filter(n=>n.kind==='Issue'))map.set(node.id,cell(left,'议题',node.name,'hub'))
  for(const n of articles){
    const a=cell(mid,t.support_ids.includes(n.id)?'回答依据':'关联条文',Object.fromEntries(n.properties).label||n.name,'article',()=>read(n))
    articleNodes.set(n.id,a)
    map.set(n.id,a)
    const law=graph.nodes.find(other=>other.kind==='Law'&&graph.links.some(e=>e.left===n.id&&e.right===other.id))
    if(law&&!map.has(law.id))map.set(law.id,cell(right,'所属文件',law.name,'law'))
  }
  for(const edge of graph.links){
    if(map.has(edge.left)&&map.has(edge.right))connecting.push([map.get(edge.left),map.get(edge.right),true])
  }
  read(supports[0])
}

function evidencePanel(box,n,focus){
  const {parts,locator,body}=n.evidence
  const chars=Array.from(body), paths=data.paths
  const area=add(box,'section','','mined')
  const head=add(area,'div','','row')
  add(head,'h3','5W1H · 原文抽取')
  add(head,'span','规则候选 · 待核对','tag gold')
  const nav=add(area,'div','','tools')
  const detail=add(area,'div')
  function show(pos){
    nav.replaceChildren()
    detail.replaceChildren()
    if(parts.length>1)parts.forEach((part,i)=>button(nav,'句段 '+(i+1),()=>show(i),i===pos))
    const [start,end,suffix,parent,hits,links]=parts[pos]
    add(detail,'small',locator+suffix+' · 字符 '+start+'–'+end)
    if(parent!==null){
      const lead=parts.find(p=>p[0]===parent)
      if(lead)add(detail,'p',chars.slice(lead[0],lead[1]).join(''),'muted')
    }
    const quote=add(detail,'p','','literal')
    const text=chars.slice(start,end)
    const value=i=>text.slice(hits[i][1],hits[i][2]).join('')
    function highlight(i){
      quote.replaceChildren()
      if(i===null){quote.textContent=text.join('');return}
      const [,a,b]=hits[i]
      quote.append(text.slice(0,a).join(''))
      add(quote,'mark',value(i))
      quote.append(text.slice(b).join(''))
    }
    highlight(null)
    for(const [a,p,b] of links){
      const line=add(detail,'div','','pair')
      const endPoint=i=>button(line,value(i),()=>highlight(i))
      endPoint(a)
      add(line,'small',p+' →')
      endPoint(b)
    }
    const types=add(detail,'div','','tools')
    const bucket=add(detail,'div')
    function selectType(dim){
      types.replaceChildren()
      bucket.replaceChildren()
      for(const d of Object.keys(data.taxonomy)){
        const count=hits.filter(([id])=>paths[id][0]===d).length
        if(count)button(types,d+' '+count,()=>selectType(d),d===dim)
      }
      hits.forEach(([id],i)=>{
        const [root,group,kind]=paths[id]
        if(root!==dim)return
        const row=button(bucket,'',()=>highlight(i),undefined,'pick')
        add(row,'small',group+' / '+kind)
        add(row,'strong',value(i))
      })
      highlight(null)
    }
    selectType(Object.keys(data.taxonomy).find(d=>hits.some(([id])=>paths[id][0]===d)))
    add(detail,'small','点词语可定位原文。请结合前提、否定词和例外阅读，候选不参与答复。')
  }
  const at=parts.findIndex(([a,b])=>focus&&chars.slice(a,b).join('').includes(focus))
  show(at<0?0:at)
}

function overview(){
  const graph=data.graph
  const labels={REFERENCES:'引用',PART_OF:'属于',IN_CHAPTER:'所在章',MENTIONS:'提及',CITES:'援引',REPEALS_PARA_1:'废止第一款'}
  const kinds={Issue:'议题',Law:'文件',Chapter:'章节',Article:'条文',Annex:'附录',Actor:'主体',Concept:'概念'}
  function explore(i,offset=0){
    const n=graph.nodes[i],box=clear('nodeInfo')
    clear('mapResults')
    const targets=[]
    for(const [left,rel,right] of graph.links){
      if(i===left)targets.push([right,'→ '+(labels[rel]||rel)])
      if(i===right)targets.push([left,'← '+(labels[rel]||rel)])
    }
    add(box,'h2',n.name)
    add(box,'small',kinds[n.kind]+' · '+targets.length+' 条直接关系')
    if(n.evidence)evidencePanel(box,n,el('term').value.trim())
    const list=add(box,'div')
    list.id='neighbors'
    for(const [id,link] of targets.slice(offset,offset+6)){
      button(list,link+'　'+graph.nodes[id].name,()=>explore(id))
    }
    const nav=add(box,'div','','tools')
    if(offset)button(nav,'上一页',()=>explore(i,offset-6))
    if(offset+6<targets.length)button(nav,'下一页',()=>explore(i,offset+6))
    if(targets.length>6)add(nav,'small',1+offset/6+' / '+Math.ceil(targets.length/6))
  }
  GraphView.prototype.overview.call({explore:({node_id})=>explore(node_id)},{
    nodes:graph.nodes.map((n,id)=>({...n,id})),links:graph.links
  })
  const canvas=el('diagram').querySelector('canvas')
  canvas.style.width='min(100%,69vh)'
  canvas.style.margin='auto'
  const example=part=>new Set(part[5].map(link=>link[1])).size>=3
  const sample=graph.nodes.findIndex(n=>n.evidence&&example(n.evidence.parts[0])&&n.evidence.parts[0][5].length===3)
  if(sample>=0)button(el('mapControls'),'查看 5W1H 示例 · '+graph.nodes[sample].name,()=>{
    const n=graph.nodes[sample]
    el('term').value=n.name
    explore(sample)
  })
  function search(offset=0){
    const term=el('term').value.trim()
    const box=clear('mapResults')
    clear('nodeInfo')
    const matches=[]
    graph.nodes.forEach((n,i)=>{
      const title=n.name.includes(term)||n.aliases?.some(s=>s.includes(term))
      if(title||n.evidence?.body.includes(term))matches.push({n,i,title})
    })
    matches.sort((a,b)=>Number(b.title)-Number(a.title)||a.n.name.length-b.n.name.length)
    if(!matches.length)add(box,'p','没有匹配的节点，可试试更短的名称。','note')
    for(const {n,i} of matches.slice(offset,offset+7))button(box,n.name+' · '+kinds[n.kind],()=>explore(i))
    if(matches.length>7){
      const nav=add(box,'div','','tools')
      if(offset)button(nav,'上一页',()=>search(offset-7))
      if(offset+7<matches.length)button(nav,'下一页',()=>search(offset+7))
      add(nav,'small',(1+offset/7)+' / '+Math.ceil(matches.length/7))
    }
  }
  el('term').oninput=()=>search()
  const initial=graph.nodes.findIndex(n=>n.kind==='Issue'&&n.name===data.cases[0].name)
  if(initial>=0)explore(initial)
}
function scores(group){
  const tabs=clear('suites'),box=clear('compare'),summary=clear('summary')
  const r=data.reports.ranking?.[group], d=data.reports.dialogue
  const intent=data.reports.intent
  if(r||intent){
    for(const [key,title] of [['holdout','独立验证集'],['development','开发集']]){
      if(data.reports.ranking?.[key])button(tabs,title,()=>scores(key),key===group)
    }
    if(intent)button(tabs,'口语识别',()=>scores('intent'),group==='intent')
  }
  if(group==='intent'&&intent){
    add(box,'h2','规则能听懂多少口语问法？')
    const n=intent.n-intent.should_reject
    add(box,'p',intent.n+' 道模拟首问，涵盖合同、加班、年假、工伤与拒识。','note')
    for(const [label,hit,total] of [['全部首问',intent.correct,intent.n],['单主题识别',intent.correct_suggestions,n],['正确拒识',intent.correct_rejections,intent.should_reject]]){
      const bar=add(box,'div','','bar'),row=add(bar,'div','','row')
      add(row,'b',label);add(row,'b',hit+' / '+total)
      add(add(bar,'div','','track'),'div','','winner').style.width=(total?hit/total*100:0)+'%'
    }
    add(box,'p','待验证：模型能否补回漏识别的 '+(n-intent.correct_suggestions)+' 道单主题问句，同时避免误接多主题和域外问题？','note')
    add(summary,'h2','双模型对照实验')
    add(summary,'p','硅基流动 Qwen 与 OpenAI 使用相同问句、选项和候选条文。本页只展示离线规则成绩。','note')
    add(summary,'h3','实验一　建议问法').style.marginTop='22px'
    add(summary,'p','选一个最匹配的问法，无法确定时放弃。用户确认后才开始新对话。','note')
    add(summary,'h3','实验二　选择条文').style.marginTop='22px'
    add(summary,'p','对比向量和等权融合两组候选。每组最多三条，统计模型选对、选错和放弃的次数。','note')
    return
  }
  if(r){
    add(box,'h2','目标条文排进前三名了吗？')
    add(box,'p',r.graph.n+' 道构造问句 · 条形长度表示前三命中比例','note')
    for(const [key,label] of [['graph','仅图谱'],['vector','仅稀疏向量'],['hybrid','原融合'],['balanced','等权融合']]){
      const m=r[key],bar=add(box,'div','','bar'),row=add(bar,'div','','row')
      add(row,'b',label)
      add(row,'b',Math.round(m.n*m['hits@3'])+' / '+m.n)
      const track=add(bar,'div','','track')
      add(track,'div','',key==='balanced'?'winner':'').style.width=m['hits@3']*100+'%'
      add(bar,'small','首位命中 '+Math.round(m.n*m['hits@1'])+' / '+m.n+'　　 MRR@5　'+m['mrr@5'].toFixed(4))
    }
    add(box,'p','前五名中首个目标条文的排名倒数取平均即 MRR@5，未找到按零计。','note')
  }else add(box,'p','暂无匹配当前图谱版本的检索报告。')
  add(summary,'h2','多轮问答回归')
  if(d){
    const dl=add(summary,'dl')
    for(const [k,v] of [['构造对话',d.conversations+' 组'],['对话轮次',d.turns+' 轮'],['通过断言',d.passed+' / '+d.turns],['更正轮通过',d.correction_passed+' / '+d.corrections]]){
      const item=add(dl,'div');add(item,'dt',k);add(item,'dd',v,'stat')
    }
    add(summary,'p','检查追问、已确认条件、引用片段和更正后的旧依据清理。更正轮包括从已知改为不确定等情况。','note')
  }else add(summary,'p','暂无匹配当前图谱版本的对话报告。')
  add(summary,'hr').style.cssText='border:0;border-top:1px solid var(--line);margin:22px 0'
  add(summary,'h3','实验边界')
  add(summary,'p','以上结果来自构造题集，仅反映检索排名和指定断言。尚未衡量真实咨询准确率、幻觉率或大模型增益。','note')
  add(summary,'p','当前答复由规则和已核对的原文生成。模型可按需建议问法或比较候选条文，不能更改已核验的引用。','note')
}
reset(0)
select('Case')
