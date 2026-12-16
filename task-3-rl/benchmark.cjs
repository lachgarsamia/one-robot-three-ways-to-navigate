const els={},ctx=new Proxy({},{get:()=>()=>{}})
global.document={getElementById:id=>els[id]??={selectedIndex:0,getContext:()=>ctx,getBoundingClientRect:()=>({left:0,top:0,width:600,height:400})}}
global.setInterval=()=>{}
eval(require('fs').readFileSync('Navigate.html','utf8').split('<script>')[1].split('</script>')[0]+ `
let csv=['controller,noise_cm,map,outcome,metres,seconds'];
for(let [mode,noise] of [[0,0],[0,1],[0,2],[2,0]]){
 $('policy').selectedIndex=mode;$('noise').selectedIndex=noise;let n=0;
 for(index=0;index<100;index++){load();while(!end)tick();n+=Number(end==='Goal reached');csv.push([mode?'A*':'PPO',[0,5,15][noise],index+1,end,dist.toFixed(3),steps/10].join(','))}
 console.log(mode,noise,n)
}
require('fs').writeFileSync('benchmark.csv',csv.join(String.fromCharCode(10)))
for(let f of [true,false]){scenario(f);$('compare').onclick();console.log($('report').innerHTML)}
$('clear').onclick();$('edit').selectedIndex=4;C.onclick({clientX:200,clientY:0});C.onclick({clientX:200,clientY:400});if(route.length)throw Error('wall');
`)
