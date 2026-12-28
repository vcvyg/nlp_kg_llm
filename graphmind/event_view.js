'use strict'
// Search and inspect whole events. Never join lexical mentions into an assertion.
const normRows=data.graph.nodes.flatMap(node=>(node.evidence?.events||[]).map(event=>({node,event})))
const normFilters=Object.create(null)
const normTerm=el('evTerm')
function normOption(key,title,values){
  const field=add(el('evFilters'),'select')
  normFilters[key]=field
  field.setAttribute('aria-label',title)
  field.add(new Option(title,''))
  for(const value of new Set(values))field.add(new Option(value,value))
  field.onchange=()=>normSearch()
}
function normDetail({event:e,node}){
  const box=clear('evDetail'), evidence=node.evidence, text=Array.from(evidence.body)
  const title=add(box,'div','','row')
  add(title,'h2',e.locator)
  add(title,'span','自动候选 · 待复核','tag gold')
  const quote=add(box,'div','','evSource')
  const slice=(a,b)=>text.slice(a,b).join('')
  function locate(a,b){
    quote.replaceChildren()
    for(const [start,end,suffix] of evidence.parts){
      if(start!==e.start && !(start<=a&&b<=end) &&
         !(start<=e.action_start&&e.action_start<end) &&
         !(e.cue&&start<=e.cue.start&&e.cue.start<end))continue
      const paragraph=add(quote,'p')
      if(suffix)add(paragraph,'small',suffix+'　')
      if(start<=a&&b<=end){
        paragraph.append(slice(start,a))
        add(paragraph,'mark',slice(a,b))
        paragraph.append(slice(b,end))
      }else paragraph.append(slice(start,end))
    }
  }
  const action=()=>locate(e.action_start,e.action_start+Array.from(e.action).length)
  if(e.cue)locate(e.cue.start,e.cue.end)
  else action()
  const top=add(box,'div','','row')
  const negative=/禁止|否定|排除|豁免/.test(e.mode)
  button(top,e.mode+' · '+e.action,action,undefined,'evHead'+(negative?' negative':''))
  add(top,'small',e.event_type.join(' / '))
  const tree=add(box,'div','','evBranch')
  for(const dim of Object.keys(data.taxonomy)){
    const edges=e.relations.filter(r=>r.path[0]===dim)
    for(const r of edges){
      const link=button(tree,'',()=>{
        tree.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b===link)))
        locate(r.start,r.end)
      })
      const label=add(link,'div')
      add(label,'small',dim+' · '+r.path[1])
      add(label,'b',r.predicate+(r.alternative?'（任选其一）':''))
      const value=add(link,'div')
      add(value,'span',r.value)
      add(value,'small',r.entity_type.slice(1).join(' / '))
    }
  }
  add(box,'p','点选角色或条件，回看它在原文中的位置。角色只对当前事件有效。','note')
  const whole=add(box,'details')
  add(whole,'summary','Where · 法条位置与完整原文')
  add(whole,'small',evidence.locator+' · 资料版本 '+evidence.version)
  add(whole,'p',evidence.body)
  if(/^https?:\/\//.test(evidence.url)){
    const a=add(whole,'a','查看原始出处 ↗')
    a.href=evidence.url;a.target='_blank';a.rel='noopener noreferrer'
  }
}
function normSearch(){
  const term=normTerm.value.trim()
  const {mode,dim,role,kind}=normFilters
  const list=clear('evList')
  const exact=data.graph.nodes.some(n=>n.name===term||n.aliases?.includes(term))
  const results=normRows.filter(({event:e,node:n})=>
    (!exact||n.name===term||n.aliases?.includes(term))&&
    (!mode.value||e.mode===mode.value)&&
    (!term||e.locator.includes(term)||n.name.includes(term)||n.aliases?.includes(term)||e.action.includes(term)||
      e.relations.some(r=>r.value.includes(term))||
      Array.from(n.evidence.body).slice(e.start,e.end).join('').includes(term))&&
    e.relations.some(r=>(!dim.value||r.path[0]===dim.value)&&(!role.value||r.predicate===role.value)&&
      (!kind.value||r.entity_type[2]===kind.value)))
  el('evTotal').textContent=results.length+' 个事件'
  if(!results.length){
    add(clear('evDetail'),'p','这个组合暂时没有候选事件。可重置筛选，或到领域全图检索原文。')
    return
  }
  let active
  for(const item of results){
    const e=item.event
    const btn=button(list,'',()=>{
      if(active)active.setAttribute('aria-pressed','false')
      active=btn;btn.setAttribute('aria-pressed','true')
      normDetail(item)
    },false)
    add(btn,'span',e.mode,'tag'+(/禁止|否定|排除/.test(e.mode)?' gold':''))
    add(btn,'b',e.action)
    add(btn,'small',item.node.name+e.locator.slice(item.node.evidence.locator.length))
    const cue=e.relations.find(r=>r.path[0]==='Who'||r.path[0]==='Why')
    if(cue)add(btn,'small',cue.predicate+' · '+cue.value.slice(0,22))
  }
  list.firstElementChild.click()
  list.scrollTop=0
}
function openNorm(term){
  normTerm.value=term
  Object.values(normFilters).forEach(f=>f.value='')
  select('Norm')
  normSearch()
}
function setupNorm(){
  el('showNorm').hidden=!normRows.length
  if(!normRows.length)return
  const edges=normRows.flatMap(r=>r.event.relations)
  normOption('mode','规范类型',normRows.map(r=>r.event.mode))
  normOption('dim','5W1H 维度',Object.keys(data.taxonomy))
  normOption('role','关系类型',edges.map(r=>r.predicate))
  normOption('kind','实体类型',edges.map(r=>r.entity_type[2]))
  const examples=el('evExamples')
  for(const [label,term] of data.eventExamples)button(examples,label,()=>openNorm(term))
  el('evCount').textContent=new Set(normRows.map(r=>r.node)).size+' 条正文 · '+normRows.length+' 个候选事件 · '+edges.length+' 条语义关系'
  el('showNorm').onclick=()=>openNorm(data.eventExamples[0]?.[1]||'')
  el('evClear').onclick=()=>openNorm('')
  normTerm.oninput=()=>normSearch()
}
setupNorm()
