const {frontier,aggregate,scale}=require('./pareto.js')
const assert=require('node:assert/strict')
const p=[{ndcg:.1,coverage:.6},{ndcg:.2,coverage:.4},{ndcg:.18,coverage:.4},
         {ndcg:.1,coverage:.5},{ndcg:.1,coverage:.6}]
assert.deepEqual(frontier(p,'coverage'),[p[1],p[0],p[4]])
assert.deepEqual(frontier(p.slice(2,4),'coverage'),[p[2],p[3]])
const s=[42,43,44].map((seed,i)=>({w:.5,seed,epoch:i,ndcg:seed/100,novelty:.37}))
assert.equal(aggregate(s,'mean').ndcg,.43)
assert.equal(aggregate(s,42).ndcg,.42)
assert.equal(aggregate(s.slice(1),'mean'),null)
assert.equal(aggregate([...s.slice(1),s[1]],'mean'),null)
for(const v of [[0],[1],[.034,.0340001],[.4,.7]]){
 const x=scale(v,20,600,6,true)
 assert(x.ticks.length>0&&x.ticks.length<=8)
 assert(v.every(t=>x.at(t)>=20&&x.at(t)<=600))
}
const cov=s.map((r,i)=>({...r,coverage:(i+2)/10}))
assert(Math.abs(aggregate(cov,'mean').coverage-.3)<1e-12)
assert.equal(aggregate([cov[0],cov[1],s[2]],'mean').coverage,undefined)
assert.equal(aggregate(cov,44).coverage,.4)
const {paretoArms}=require('./pareto.js')
const allArms=['fixed_0','fixed_0.25','fixed_0.5','fixed_0.75','fixed_1','output_concat',
  'decoder_additive','decoder_film','output_film','classic','ray','integrated'].map(key=>[key])
assert.deepEqual(paretoArms(allArms),allArms.slice(0,9))
assert.equal(allArms.length,12)
