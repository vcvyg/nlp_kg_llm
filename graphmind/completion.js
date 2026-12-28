// All matching stays in the browser. A completion only appends to the draft.
function completions(draft, contextual, catalog, limit = 300, patterns = []) {
  if (!draft.trim() || draft.length >= limit) return []
  const full = draft.trimStart()
  const fragment = full.split(/[，,。！？!?；;\n]/u).pop().trimStart()
  // Prefer the current question. Complete the whole prefix first, even if
  // it includes punctuation. Never change existing words or invent a number.
  for (const part of new Set([full, fragment])) {
    if (!part) continue
    const number = part.match(/\d{1,3}/u)?.[0]
    const instantiate = text => number ? text.replace('{n}',number) : text.split('{n}')[0]
    const replies = contextual.map(t=>instantiate(t.replace(/\d+/u,'{n}')))
    for (const pool of [replies, [...catalog,...patterns.map(instantiate)]]) {
      const results = new Set()
      for (const phrase of pool) {
        if (!phrase.startsWith(part) || phrase === part) continue
        const next = draft + phrase.slice(part.length)
        if (next.length <= limit) results.add(next)
        if (results.size === 3) break
      }
      if (results.size) return [...results]
    }
  }
  return []
}

class DraftCompletion {
  constructor(input) {
    this.input = input
    this.context = []
    this.catalog = []
    this.composing = false
    this.list = document.getElementById(input.id+'List')
    this.ghost = document.getElementById(input.id+'Ghost')
    this.hide()
    input.setAttribute('role','combobox')
    input.setAttribute('aria-autocomplete','both')
    input.setAttribute('aria-controls',this.list.id)
    input.autocomplete = 'off'
    input.addEventListener('compositionstart',()=>{this.composing=true;this.hide()})
    input.addEventListener('compositionend',()=>{this.composing=false;this.render()})
    for (const event of ['input','focus','click']) input.addEventListener(event,()=>this.render())
    // Keep focus through the submit click. Collapsing a list above the
    // form on pointerdown would move the button before pointerup.
    input.form.querySelector('button').addEventListener('pointerdown',e=>{
      if (this.items.length && e.button===0) e.preventDefault()
    })
    input.addEventListener('blur',()=>this.hide())
    input.addEventListener('scroll',()=>this.align())
    input.addEventListener('keydown',e=>{
      if (e.isComposing || this.composing || e.keyCode===229 || !this.items.length ||
          e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return
      if (e.key==='Escape') {e.preventDefault();this.hide();return}
      if (!this.atEnd()) {this.hide();return}
      if (e.key==='ArrowDown'||e.key==='ArrowUp') {
        e.preventDefault()
        this.navigated=true
        this.select((this.active+(e.key==='ArrowDown'?1:-1)+this.items.length)%this.items.length)
      } else if (e.key==='Tab'||e.key==='ArrowRight'||(e.key==='Enter'&&this.navigated)) {
        e.preventDefault()
        this.accept(this.active)
      } else if (['ArrowLeft','Home'].includes(e.key)) this.hide()
      // Enter alone submits the typed draft. After arrow navigation it accepts a choice.
    })
  }

  atEnd() {
    return this.input.selectionStart===this.input.value.length &&
           this.input.selectionEnd===this.input.value.length
  }

  hide() {
    this.navigated=false
    this.items=[]
    this.list.hidden=true
    this.list.replaceChildren()
    this.ghost.replaceChildren()
    this.input.setAttribute('aria-expanded','false')
    this.input.removeAttribute('aria-activedescendant')
  }

  render() {
    this.hide()
    const field=this.input
    if (document.activeElement!==field || this.composing || !this.atEnd()) return
    this.items=completions(field.value,this.context,this.catalog,field.maxLength,this.patterns)
    if (!this.items.length) return
    this.draft=field.value
    this.list.hidden=false
    this.items.forEach((text,i)=>{
      const item=document.createElement('div')
      item.id=this.list.id+i
      item.setAttribute('role','option')
      item.textContent=text
      item.onpointerdown=e=>e.preventDefault()
      item.onclick=()=>this.accept(i)
      this.list.append(item)
    })
    field.setAttribute('aria-expanded','true')
    this.select(0)
  }

  select(i) {
    this.active=i
    for (const item of this.list.children) item.setAttribute('aria-selected',String(item===this.list.children[i]))
    this.input.setAttribute('aria-activedescendant',this.list.children[i].id)
    const prefix=document.createElement('span')
    prefix.style.visibility='hidden'
    prefix.textContent=this.draft
    this.ghost.replaceChildren(prefix,this.items[i].slice(this.draft.length))
    this.align()
  }

  align() {
    this.ghost.scrollLeft=this.input.scrollLeft
  }

  accept(i) {
    if (this.input.value!==this.draft || !this.items[i] || !this.atEnd()) return this.hide()
    this.input.value=this.items[i]
    this.hide()
    this.input.focus()
    this.input.setSelectionRange(this.input.value.length,this.input.value.length)
  }
}
if (typeof module!=='undefined') module.exports={completions}
