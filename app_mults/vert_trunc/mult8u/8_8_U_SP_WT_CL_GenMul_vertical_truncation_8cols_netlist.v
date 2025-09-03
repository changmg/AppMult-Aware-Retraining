/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Mon Sep  1 20:33:35 2025
/////////////////////////////////////////////////////////////


module mult_8x8_seq ( clk, in, w, out );
  input [7:0] in;
  input [7:0] w;
  output [15:0] out;
  input clk;
  wire   n128, n129, n130, n131, n132, n133, n134, n135, n136, n137, n138,
         n139, n140, n141, n142, n143, n144, n145, n146, n147, n148, n149,
         \out[0] , n151, n152, n153, n154, n155, n156, n157, n158, n159, n160,
         n161, n162, n163, n164, n165, n166, n167, n168, n169, n170, n171,
         n172, n173, n174, n175, n176, n177, n178, n179, n180, n181, n182,
         n183, n184, n185, n186, n187, n188, n189, n190, n191, n192, n193,
         n194, n195, n196, n197, n198, n199, n200, n201, n202, n203, n204,
         n205, n206, n207, n208, n209, n210, n211, n212, n213, n214, n215,
         n216, n217, n218, n219, n220, n221, n222, n223, n224, n225, n226,
         n227, n228, n229, n230, n231, n232, n233, n234, n235, n236, n237,
         n238, n239, n240, n241, n242, n243, n244, n245, n246, n247, n248,
         n249, n250, n251, n252, n253, n254, n255, n256, n257, n258, n259,
         n260, n261, n262, n263, n264, n265, n266, n267, n268, n269, n270,
         n271, n272, n273;
  wire   [7:0] in_reg;
  wire   [7:0] w_reg;
  assign out[7] = \out[0] ;
  assign out[6] = \out[0] ;
  assign out[5] = \out[0] ;
  assign out[4] = \out[0] ;
  assign out[3] = \out[0] ;
  assign out[2] = \out[0] ;
  assign out[1] = \out[0] ;
  assign out[0] = \out[0] ;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[7]  ( .D(n143), .CLK(clk), .QN(in_reg[7])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[6]  ( .D(n142), .CLK(clk), .QN(in_reg[6])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n141), .CLK(clk), .QN(in_reg[5])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n140), .CLK(clk), .QN(in_reg[4])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n139), .CLK(clk), .QN(in_reg[3])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n138), .CLK(clk), .QN(in_reg[2])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[1]  ( .D(n137), .CLK(clk), .QN(in_reg[1])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[7]  ( .D(n136), .CLK(clk), .QN(w_reg[7]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[6]  ( .D(n135), .CLK(clk), .QN(w_reg[6]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n134), .CLK(clk), .QN(w_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n133), .CLK(clk), .QN(w_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n132), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n131), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[1]  ( .D(n130), .CLK(clk), .QN(w_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[15]  ( .D(n149), .CLK(clk), .QN(out[15]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[14]  ( .D(n144), .CLK(clk), .QN(out[14]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[13]  ( .D(n146), .CLK(clk), .QN(out[13]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[12]  ( .D(n145), .CLK(clk), .QN(out[12]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n147), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n129), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[9]  ( .D(n128), .CLK(clk), .QN(out[9]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[8]  ( .D(n148), .CLK(clk), .QN(out[8]) );
  TIELOx1_ASAP7_75t_R U151 ( .L(\out[0] ) );
  AOI22xp33_ASAP7_75t_R U152 ( .A1(in_reg[6]), .A2(w_reg[3]), .B1(in_reg[7]), 
        .B2(w_reg[2]), .Y(n203) );
  AOI22xp33_ASAP7_75t_R U153 ( .A1(w_reg[6]), .A2(in_reg[5]), .B1(in_reg[6]), 
        .B2(w_reg[5]), .Y(n194) );
  OAI21xp33_ASAP7_75t_R U154 ( .A1(n203), .A2(n202), .B(n201), .Y(n218) );
  OAI21xp33_ASAP7_75t_R U155 ( .A1(n197), .A2(n196), .B(n195), .Y(n207) );
  OAI21xp33_ASAP7_75t_R U156 ( .A1(n194), .A2(n196), .B(n193), .Y(n195) );
  OAI22xp33_ASAP7_75t_R U157 ( .A1(n169), .A2(n199), .B1(n168), .B2(n206), .Y(
        n192) );
  OAI21xp33_ASAP7_75t_R U158 ( .A1(n154), .A2(n203), .B(n202), .Y(n153) );
  OAI21xp33_ASAP7_75t_R U159 ( .A1(n248), .A2(n247), .B(n246), .Y(n263) );
  OAI21xp33_ASAP7_75t_R U160 ( .A1(n165), .A2(n164), .B(n273), .Y(n128) );
  INVxp33_ASAP7_75t_R U161 ( .A(w[2]), .Y(n131) );
  INVxp33_ASAP7_75t_R U162 ( .A(w[3]), .Y(n132) );
  INVxp33_ASAP7_75t_R U163 ( .A(w[4]), .Y(n133) );
  INVxp33_ASAP7_75t_R U164 ( .A(w[5]), .Y(n134) );
  INVxp33_ASAP7_75t_R U165 ( .A(w[6]), .Y(n135) );
  INVxp33_ASAP7_75t_R U166 ( .A(w[7]), .Y(n136) );
  INVxp33_ASAP7_75t_R U167 ( .A(in[1]), .Y(n137) );
  INVxp33_ASAP7_75t_R U168 ( .A(in[7]), .Y(n143) );
  INVxp33_ASAP7_75t_R U169 ( .A(w[1]), .Y(n130) );
  INVxp33_ASAP7_75t_R U170 ( .A(in[4]), .Y(n140) );
  INVxp33_ASAP7_75t_R U171 ( .A(in[5]), .Y(n141) );
  INVxp33_ASAP7_75t_R U172 ( .A(in[6]), .Y(n142) );
  INVxp33_ASAP7_75t_R U173 ( .A(in[2]), .Y(n138) );
  INVxp33_ASAP7_75t_R U174 ( .A(in[3]), .Y(n139) );
  NAND2xp33_ASAP7_75t_R U175 ( .A(w_reg[7]), .B(in_reg[1]), .Y(n161) );
  NAND2xp33_ASAP7_75t_R U176 ( .A(w_reg[6]), .B(in_reg[2]), .Y(n160) );
  NAND2xp33_ASAP7_75t_R U177 ( .A(w_reg[5]), .B(in_reg[3]), .Y(n159) );
  FAx1_ASAP7_75t_R U178 ( .A(n161), .B(n160), .CI(n159), .SN(n152) );
  NAND2xp33_ASAP7_75t_R U179 ( .A(in_reg[6]), .B(w_reg[2]), .Y(n158) );
  NAND2xp33_ASAP7_75t_R U180 ( .A(in_reg[4]), .B(w_reg[4]), .Y(n157) );
  NAND2xp33_ASAP7_75t_R U181 ( .A(in_reg[5]), .B(w_reg[3]), .Y(n156) );
  FAx1_ASAP7_75t_R U182 ( .A(n158), .B(n157), .CI(n156), .SN(n151) );
  XOR2xp5_ASAP7_75t_R U183 ( .A(n152), .B(n151), .Y(n258) );
  NAND3xp33_ASAP7_75t_R U184 ( .A(in_reg[7]), .B(n258), .C(w_reg[1]), .Y(n257)
         );
  INVxp33_ASAP7_75t_R U185 ( .A(n257), .Y(n165) );
  NAND2xp33_ASAP7_75t_R U186 ( .A(n152), .B(n151), .Y(n223) );
  INVxp33_ASAP7_75t_R U187 ( .A(n223), .Y(n155) );
  NAND4xp25_ASAP7_75t_R U188 ( .A(in_reg[6]), .B(in_reg[7]), .C(w_reg[3]), .D(
        w_reg[2]), .Y(n201) );
  INVxp33_ASAP7_75t_R U189 ( .A(n201), .Y(n154) );
  NAND2xp33_ASAP7_75t_R U190 ( .A(in_reg[5]), .B(w_reg[4]), .Y(n202) );
  OAI31xp33_ASAP7_75t_R U191 ( .A1(n154), .A2(n202), .A3(n203), .B(n153), .Y(
        n222) );
  HAxp5_ASAP7_75t_R U192 ( .A(n155), .B(n222), .SN(n229) );
  MAJIxp5_ASAP7_75t_R U193 ( .A(n158), .B(n157), .C(n156), .Y(n213) );
  MAJIxp5_ASAP7_75t_R U194 ( .A(n161), .B(n160), .C(n159), .Y(n212) );
  NAND2xp33_ASAP7_75t_R U195 ( .A(w_reg[5]), .B(in_reg[4]), .Y(n206) );
  NAND2xp33_ASAP7_75t_R U196 ( .A(w_reg[7]), .B(in_reg[2]), .Y(n205) );
  NAND2xp33_ASAP7_75t_R U197 ( .A(w_reg[6]), .B(in_reg[3]), .Y(n204) );
  FAx1_ASAP7_75t_R U198 ( .A(n206), .B(n205), .CI(n204), .SN(n214) );
  INVxp33_ASAP7_75t_R U199 ( .A(n214), .Y(n162) );
  FAx1_ASAP7_75t_R U200 ( .A(n213), .B(n212), .CI(n162), .SN(n230) );
  INVxp33_ASAP7_75t_R U201 ( .A(n230), .Y(n163) );
  HAxp5_ASAP7_75t_R U202 ( .A(n229), .B(n163), .SN(n164) );
  NAND2xp33_ASAP7_75t_R U203 ( .A(n165), .B(n164), .Y(n273) );
  NAND2xp33_ASAP7_75t_R U204 ( .A(w_reg[6]), .B(in_reg[6]), .Y(n174) );
  NAND2xp33_ASAP7_75t_R U205 ( .A(w_reg[5]), .B(in_reg[7]), .Y(n170) );
  NAND2xp33_ASAP7_75t_R U206 ( .A(w_reg[7]), .B(in_reg[5]), .Y(n169) );
  MAJIxp5_ASAP7_75t_R U207 ( .A(n174), .B(n170), .C(n169), .Y(n171) );
  NAND2xp33_ASAP7_75t_R U208 ( .A(in_reg[6]), .B(w_reg[7]), .Y(n168) );
  INVxp33_ASAP7_75t_R U209 ( .A(n168), .Y(n167) );
  INVxp33_ASAP7_75t_R U210 ( .A(n174), .Y(n253) );
  NAND3xp33_ASAP7_75t_R U211 ( .A(n253), .B(in_reg[7]), .C(w_reg[7]), .Y(n166)
         );
  A2O1A1Ixp33_ASAP7_75t_R U212 ( .A1(in_reg[7]), .A2(w_reg[6]), .B(n167), .C(
        n166), .Y(n172) );
  HAxp5_ASAP7_75t_R U213 ( .A(n171), .B(n172), .SN(n181) );
  NAND2xp33_ASAP7_75t_R U214 ( .A(w_reg[5]), .B(in_reg[5]), .Y(n200) );
  NOR2xp33_ASAP7_75t_R U215 ( .A(n174), .B(n200), .Y(n196) );
  NAND2xp33_ASAP7_75t_R U216 ( .A(w_reg[6]), .B(in_reg[4]), .Y(n199) );
  NOR2xp33_ASAP7_75t_R U217 ( .A(n196), .B(n192), .Y(n178) );
  FAx1_ASAP7_75t_R U218 ( .A(n253), .B(n170), .CI(n169), .SN(n177) );
  NOR2xp33_ASAP7_75t_R U219 ( .A(n178), .B(n177), .Y(n180) );
  NAND2xp33_ASAP7_75t_R U220 ( .A(n181), .B(n180), .Y(n185) );
  INVxp33_ASAP7_75t_R U221 ( .A(n171), .Y(n173) );
  NOR2xp33_ASAP7_75t_R U222 ( .A(n173), .B(n172), .Y(n252) );
  INVxp33_ASAP7_75t_R U223 ( .A(n252), .Y(n176) );
  NAND3xp33_ASAP7_75t_R U224 ( .A(in_reg[7]), .B(w_reg[7]), .C(n174), .Y(n175)
         );
  HAxp5_ASAP7_75t_R U225 ( .A(n176), .B(n175), .SN(n182) );
  NOR2xp33_ASAP7_75t_R U226 ( .A(n185), .B(n182), .Y(n256) );
  NAND2xp33_ASAP7_75t_R U227 ( .A(w_reg[7]), .B(in_reg[3]), .Y(n198) );
  MAJIxp5_ASAP7_75t_R U228 ( .A(n200), .B(n199), .C(n198), .Y(n189) );
  AND2x2_ASAP7_75t_R U229 ( .A(in_reg[7]), .B(w_reg[4]), .Y(n191) );
  A2O1A1Ixp33_ASAP7_75t_R U230 ( .A1(w_reg[3]), .A2(in_reg[6]), .B(n189), .C(
        n191), .Y(n187) );
  INVxp33_ASAP7_75t_R U231 ( .A(n187), .Y(n179) );
  XOR2xp5_ASAP7_75t_R U232 ( .A(n178), .B(n177), .Y(n186) );
  NAND2xp33_ASAP7_75t_R U233 ( .A(n179), .B(n186), .Y(n245) );
  NOR2xp33_ASAP7_75t_R U234 ( .A(n181), .B(n180), .Y(n183) );
  NOR2xp33_ASAP7_75t_R U235 ( .A(n245), .B(n183), .Y(n244) );
  INVxp33_ASAP7_75t_R U236 ( .A(n244), .Y(n251) );
  HAxp5_ASAP7_75t_R U237 ( .A(n185), .B(n182), .SN(n250) );
  NOR2xp33_ASAP7_75t_R U238 ( .A(n251), .B(n250), .Y(n255) );
  INVxp33_ASAP7_75t_R U239 ( .A(n183), .Y(n184) );
  NAND2xp33_ASAP7_75t_R U240 ( .A(n185), .B(n184), .Y(n247) );
  HAxp5_ASAP7_75t_R U241 ( .A(n187), .B(n186), .SN(n221) );
  NAND2xp33_ASAP7_75t_R U242 ( .A(in_reg[6]), .B(w_reg[3]), .Y(n190) );
  NAND3xp33_ASAP7_75t_R U243 ( .A(n189), .B(n190), .C(n191), .Y(n188) );
  A2O1A1Ixp33_ASAP7_75t_R U244 ( .A1(n191), .A2(n190), .B(n189), .C(n188), .Y(
        n208) );
  INVxp33_ASAP7_75t_R U245 ( .A(n192), .Y(n197) );
  NAND2xp33_ASAP7_75t_R U246 ( .A(w_reg[7]), .B(in_reg[4]), .Y(n193) );
  FAx1_ASAP7_75t_R U247 ( .A(n200), .B(n199), .CI(n198), .SN(n219) );
  MAJIxp5_ASAP7_75t_R U248 ( .A(n206), .B(n205), .C(n204), .Y(n217) );
  MAJIxp5_ASAP7_75t_R U249 ( .A(n219), .B(n218), .C(n217), .Y(n209) );
  MAJIxp5_ASAP7_75t_R U250 ( .A(n208), .B(n207), .C(n209), .Y(n220) );
  NAND2xp33_ASAP7_75t_R U251 ( .A(n221), .B(n220), .Y(n248) );
  NOR2xp33_ASAP7_75t_R U252 ( .A(n247), .B(n248), .Y(n249) );
  INVxp33_ASAP7_75t_R U253 ( .A(n207), .Y(n211) );
  INVxp33_ASAP7_75t_R U254 ( .A(n208), .Y(n210) );
  FAx1_ASAP7_75t_R U255 ( .A(n211), .B(n210), .CI(n209), .SN(n228) );
  MAJIxp5_ASAP7_75t_R U256 ( .A(n214), .B(n213), .C(n212), .Y(n226) );
  AND2x2_ASAP7_75t_R U257 ( .A(in_reg[7]), .B(w_reg[3]), .Y(n216) );
  NAND4xp25_ASAP7_75t_R U258 ( .A(in_reg[6]), .B(in_reg[7]), .C(w_reg[3]), .D(
        w_reg[4]), .Y(n215) );
  A2O1A1Ixp33_ASAP7_75t_R U259 ( .A1(w_reg[4]), .A2(in_reg[6]), .B(n216), .C(
        n215), .Y(n225) );
  FAx1_ASAP7_75t_R U260 ( .A(n219), .B(n218), .CI(n217), .SN(n224) );
  MAJIxp5_ASAP7_75t_R U261 ( .A(n226), .B(n225), .C(n224), .Y(n227) );
  NAND2xp33_ASAP7_75t_R U262 ( .A(n228), .B(n227), .Y(n242) );
  HAxp5_ASAP7_75t_R U263 ( .A(n221), .B(n220), .SN(n241) );
  NOR2xp33_ASAP7_75t_R U264 ( .A(n242), .B(n241), .Y(n243) );
  NOR2xp33_ASAP7_75t_R U265 ( .A(n223), .B(n222), .Y(n232) );
  FAx1_ASAP7_75t_R U266 ( .A(n226), .B(n225), .CI(n224), .SN(n231) );
  NAND2xp33_ASAP7_75t_R U267 ( .A(n232), .B(n231), .Y(n239) );
  HAxp5_ASAP7_75t_R U268 ( .A(n228), .B(n227), .SN(n238) );
  NOR2xp33_ASAP7_75t_R U269 ( .A(n239), .B(n238), .Y(n240) );
  NAND2xp33_ASAP7_75t_R U270 ( .A(n230), .B(n229), .Y(n233) );
  HAxp5_ASAP7_75t_R U271 ( .A(n232), .B(n231), .SN(n234) );
  NOR2xp33_ASAP7_75t_R U272 ( .A(n233), .B(n234), .Y(n237) );
  INVxp33_ASAP7_75t_R U273 ( .A(n233), .Y(n236) );
  INVxp33_ASAP7_75t_R U274 ( .A(n234), .Y(n235) );
  HAxp5_ASAP7_75t_R U275 ( .A(n236), .B(n235), .SN(n272) );
  NOR2xp33_ASAP7_75t_R U276 ( .A(n273), .B(n272), .Y(n271) );
  NOR2xp33_ASAP7_75t_R U277 ( .A(n237), .B(n271), .Y(n261) );
  HAxp5_ASAP7_75t_R U278 ( .A(n239), .B(n238), .SN(n260) );
  NOR2xp33_ASAP7_75t_R U279 ( .A(n261), .B(n260), .Y(n259) );
  NOR2xp33_ASAP7_75t_R U280 ( .A(n240), .B(n259), .Y(n267) );
  HAxp5_ASAP7_75t_R U281 ( .A(n242), .B(n241), .SN(n266) );
  NOR2xp33_ASAP7_75t_R U282 ( .A(n267), .B(n266), .Y(n265) );
  NOR2xp33_ASAP7_75t_R U283 ( .A(n243), .B(n265), .Y(n264) );
  A2O1A1Ixp33_ASAP7_75t_R U284 ( .A1(n245), .A2(n247), .B(n244), .C(n248), .Y(
        n246) );
  NOR2xp33_ASAP7_75t_R U285 ( .A(n264), .B(n263), .Y(n262) );
  NOR2xp33_ASAP7_75t_R U286 ( .A(n249), .B(n262), .Y(n270) );
  HAxp5_ASAP7_75t_R U287 ( .A(n251), .B(n250), .SN(n269) );
  NOR2xp33_ASAP7_75t_R U288 ( .A(n270), .B(n269), .Y(n268) );
  OA211x2_ASAP7_75t_R U289 ( .A1(n253), .A2(n252), .B(w_reg[7]), .C(in_reg[7]), 
        .Y(n254) );
  NOR4xp25_ASAP7_75t_R U290 ( .A(n256), .B(n255), .C(n268), .D(n254), .Y(n149)
         );
  A2O1A1Ixp33_ASAP7_75t_R U291 ( .A1(in_reg[7]), .A2(w_reg[1]), .B(n258), .C(
        n257), .Y(n148) );
  AO21x1_ASAP7_75t_R U292 ( .A1(n261), .A2(n260), .B(n259), .Y(n147) );
  AO21x1_ASAP7_75t_R U293 ( .A1(n264), .A2(n263), .B(n262), .Y(n146) );
  AO21x1_ASAP7_75t_R U294 ( .A1(n267), .A2(n266), .B(n265), .Y(n145) );
  AO21x1_ASAP7_75t_R U295 ( .A1(n270), .A2(n269), .B(n268), .Y(n144) );
  AO21x1_ASAP7_75t_R U296 ( .A1(n273), .A2(n272), .B(n271), .Y(n129) );
endmodule

