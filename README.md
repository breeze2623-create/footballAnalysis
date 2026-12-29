# footballAnalysis
足球学习

《读懂比赛》是一门自学课，目标是让普通球迷学会看懂比赛的技战术。学员用手机网页（H5）上课，由 AI 教练带着练、陪着看球。给自己和朋友用，不对外开放。

第一节样课《谁空着》已经做成能玩的原型：课前小测、六步课和课后小测，约 20 分钟；看球时还能打开陪看，计时、记录。

- [学习框架设计](docs/learning-framework.md)：学成什么样、五问和五级、一节课怎么上、AI 教练怎么教、怎么考、先做什么
- [课程大纲](docs/syllabus.md)：5 级 57 课，每课能看出什么、纠正什么误读
- [样课：谁空着](docs/sample-lesson.md)：一节课从头到尾的脚本、对话、评分和判定规则
- [h5](h5)：样课原型的代码

## 在自己电脑上打开

需要 [Node.js](https://nodejs.org) 20.9 或更新的版本。

```bash
cd h5
npm install
npm run build
npm start
```

电脑上打开 http://localhost:3000 。手机连同一个 Wi-Fi，打开 `http://电脑的IP:3000` 也能玩。学习记录只存在各自的浏览器里。

## 让教练听懂更随意的说法

不设置也能上完整节课，教练用规则打分。想接大模型，在 `h5/.env.local` 里写一行 DeepSeek 的 key，再重新 `npm start`：

```
DEEPSEEK_API_KEY=你的key
```

发布成网页应用时，大模型只给登录过的人用，公开链接一律用规则版，免得别人刷你的额度。

## 改代码以后

```bash
npm run typecheck
npm test
npx playwright install chromium webkit
npm run e2e
```

`npm test` 查判定规则、教练的话和大模型接口；`npm run e2e` 在安卓和 iPhone 的浏览器内核里把课从头走一遍。真实比赛画面由 `python tools/build_real_scenes.py` 生成，会下载约 1.4 GB 的公开追踪数据。
