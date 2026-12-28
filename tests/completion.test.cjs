const test = require('node:test')
const assert = require('node:assert/strict')
const {completions} = require('../graphmind/completion.js')

test('current replies take precedence, then allow a new subject',()=>{
  const replies=['我自己申请','单位申请']
  const catalog=['我没签合同','我没签合同','我加班了','我想问','我没拿到']
  assert.deepEqual(completions('我',replies,catalog),['我自己申请'])
  assert.deepEqual(completions('我没',replies,catalog),['我没签合同','我没拿到'])
  assert.equal(completions('我',[],catalog).length,3)
  assert.deepEqual(completions('没',[],catalog),[])
})

test('preserve typed clauses and numeric values',()=>{
  const options=['累计工作3年','累计工作10年','累计工作20年']
  assert.deepEqual(completions('累计',options,[]),['累计工作'])
  assert.deepEqual(completions('累计工作1',options,[]),['累计工作1年'])
  assert.deepEqual(completions('不对，累计工作12',options,[]),['不对，累计工作12年'])
  assert.deepEqual(completions('我加班了8',[],[],300,['我加班了{n}小时，工资怎么算？']),['我加班了8小时，工资怎么算？'])
  assert.deepEqual(completions('不对，由', ['不对，由单位申请'],[]),['不对，由单位申请'])
})

test('no guesses on blank, complete, oversized, or unrelated input',()=>{
  for(const text of ['',' ','公司没有','公司没签合同','公司，','公司并非']){
    assert.deepEqual(completions(text,[],['公司没签合同']),[])
  }
  assert.deepEqual(completions('公司',[],['公司没签合同'],4),[])
})
