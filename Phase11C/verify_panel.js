const fs=require('fs'),assert=require('assert');
const script=fs.readFileSync(__dirname+'/Phase11C.html','utf8').split('<script>')[1].split('</script>')[0];
const elements={model:{value:'pythia'},heads:{},bill:{},remain:{}};
const document={getElementById:k=>elements[k]};
new Function('document',script)(document);
let count=0;
for(const m of ['pythia','opt','smol']){
 elements.model.value=m;elements.model.onchange();
 const opts=Array.from(elements.heads.innerHTML.matchAll(/<option>(\d+)<\/option>/g)).map(x=>x[1]);
 assert.equal(opts.length,8);
 for(const k of opts){
  elements.heads.value=k;elements.heads.onchange();
  assert.equal((elements.bill.innerHTML.match(/<tr>/g)||[]).length,8);
  assert(!/NaN|undefined/.test(elements.bill.innerHTML+elements.remain.textContent));
  assert.equal(elements.remain.textContent.includes('='),k!==opts.at(-1));
  count++;
 }
}
console.log('All '+count+' selector combinations passed the script-level checks.')
