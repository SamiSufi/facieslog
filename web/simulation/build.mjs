import { build } from 'esbuild';
import {readFileSync,writeFileSync} from 'node:fs';
const r=await build({entryPoints:['main.mjs'],bundle:true,format:'esm',write:false,minify:true,legalComments:'inline',target:'es2020'});
const js=r.outputFiles[0].text.replaceAll('</script','<\\/script');
writeFileSync('index.html','<!-- Three.js license\n'+readFileSync('THREE-LICENSE.txt','utf8')+'\n-->\n'+readFileSync('template.html','utf8').replace('/*BUNDLE*/',()=>js));
