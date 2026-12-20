const fs=require("fs"),vm=require("vm"),assert=require("assert")
const html=fs.readFileSync(__dirname+"/../Phase11D.html","utf8")
const js=html.split("<script>")[1].split("</script>")[0]
const items=Object.fromEntries(["length","shots","unit","bill"].map(k=>[k,{value:"1",addEventListener(e,f){this.f=f}}]))
items.length.value="1024"
vm.runInNewContext(js,{document:{getElementById:x=>items[x]}})
let t=0
const rows=fs.readFileSync(__dirname+"/../results/weight_grid.csv","utf8").trim().split(/\r?\n/).slice(1)
for(const row of rows){
 const [n,k,w,r,dom]=row.split(",")
 items.length.value=n
 items.shots.value=k
 items.unit.value=w
 items.unit.f()
 assert(items.bill.textContent.includes(dom==="1"?"无法取得严格成本优势":"不足以排除成本优势"))
 t++
}
assert.equal(t,108)
console.log("PASS",t,"widget price scenarios")
